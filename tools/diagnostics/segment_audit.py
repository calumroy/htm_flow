"""Attribute layer 1 entry forecasts to the distal segments that actually fired."""
import argparse
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from boundary_suite import STREAMS, check_orders, schedule, score, write

# Same segment capacity and cell width as the trace executable.
SLOTS = 6
WIDTH = 4


def decode(line, step, expected, columns, winners):
    stamp, *parts = line.split()
    if int(stamp) != step:
        raise ValueError("Out of order segment trace")
    fired, edits = {}, set()
    for item in parts:
        if item.startswith("!"):
            slot = int(item[1:])
            if slot in edits:
                raise ValueError("Duplicate growth marker")
            edits.add(slot)
        else:
            slot, *words = map(int, item.split(","))
            if len(words) != (winners+63)//64 or any(not 0 <= w < 2**64 for w in words):
                raise ValueError("Invalid synapse mask")
            bits = sum(w << (64*i) for i, w in enumerate(words))
            if slot in fired or bits >> winners or bits.bit_count() <= winners//2:
                raise ValueError("Invalid firing segment")
            fired[slot] = bits
        if not 0 <= slot < columns*WIDTH*SLOTS:
            raise ValueError("Invalid segment ID")
    if {s//SLOTS for s in fired} != expected:
        raise ValueError("Forecast and firing segments disagree")
    return fired, edits


def activity(row):
    active, predicted, bursts = set(), set(), set()
    for item in row[5:]:
        col, mask, pred, burst = map(int, item.split(","))
        if burst:
            bursts.add(col)
        for j in range(WIDTH):
            if mask & (1 << j):
                active.add(col*WIDTH+j)
            if pred & (1 << j):
                predicted.add(col*WIDTH+j)
    return active, predicted, bursts


def observations(path, cfg):
    _, columns, winners, length, count, _, _ = cfg
    step = 0
    previous, prior, edits = set(), {}, set()
    versions = Counter()
    previous_state = None
    with path.open() as raw, path.with_suffix(".seg").open() as traces:
        lower = (line.split() for line in raw if line.split(" ", 5)[4] == "1")
        for step, (row, line) in enumerate(zip_longest(lower, traces), 1):
            if not row or not line:
                raise ValueError("Truncated trace")
            epoch, _, position = map(int, row[:3])
            if epoch != 1+(step-1)//(count*length) or position != (step-1)%length:
                raise ValueError("Unexpected presentation")
            active, predicted, bursts = activity(row)
            winners_now = {i//WIDTH for i in active}
            sources = defaultdict(list)
            for slot, mask in prior.items():
                sources[slot//SLOTS].append((slot, versions[slot], mask))
            for cell, segments in sources.items():
                if cell not in active:
                    hit = False
                elif cell//WIDTH in previous or cell//WIDTH in bursts:
                    hit = None
                else:
                    hit = True
                yield epoch, position, cell, segments, hit, previous_state, int(row[3])
            # Score the outgoing prediction before retiring the old contents.
            versions.update(edits)
            prior, edits = decode(line, step, predicted, columns, winners)
            previous = winners_now
            # An active burst contains cells outside the learning context.
            previous_state = None if bursts else frozenset(active)
        if step != count*length*220:
            raise ValueError("Incomplete training or scoring window")


def audit(path, tag):
    t = Counter()
    # Bit 1 denotes a confirmed entry, bit 2 an incorrect forecast.
    cells, slots, masks = Counter(), Counter(), Counter()
    events = []
    sole_hits = set()
    targets = defaultdict(set)
    # The attribution is retrospective. Only the separate online replay
    # uses a reliability score to decide which confirmations to accept.
    for epoch, pos, cell, segments, hit, state, token in observations(path, STREAMS[tag]):
        if epoch <= 200:
            continue
        if hit is None:
            t["ignored"] += 1
            continue
        t["confirmed" if hit else "false"] += 1
        t["multiple"] += int(len(segments) > 1)
        flag = 1 if hit else 2
        cells[cell] |= flag
        for slot, version, mask in segments:
            slots[slot, version] |= flag
            masks[slot, version, mask] |= flag
        if hit and len(segments) == 1:
            sole_hits.add(segments[0])
            if state is not None:
                targets[segments[0], state].add(token)
        if not hit:
            events.append((pos, cell, segments, state, token))
    for pos, cell, segments, state, token in events:
        if len(segments) == 1:
            t["single_false"] += 1
            t["single_same_mask"] += int(segments[0] in sole_hits)
            outcomes = targets.get((segments[0], state), set())
            if outcomes:
                t["same_active"] += 1
                t["same_active_same_input" if token in outcomes else "same_active_other_input"] += 1
                t["same_active_inside" if pos else "same_active_start"] += 1
        # A multi-segment prediction is one forecast. Count it once even if
        # several contributing segments also produced correct predictions.
        shared = any(slots[s, v] == 3 for s, v, _ in segments)
        identical = any(masks[key] == 3 for key in segments)
        for prefix in ("", "inside_" if pos else "start_"):
            t[prefix+"errors"] += 1
            t[prefix+"mixed_cell"] += int(cells[cell] == 3)
            t[prefix+"mixed_segment"] += int(shared)
            t[prefix+"same_mask"] += int(identical)
    return dict(stream=tag, cells=len(cells), mixed_cells=sum(x == 3 for x in cells.values()),
                segments=len(slots), mixed_segments=sum(x == 3 for x in slots.values()), **t)


def replay(path, exe, cfg):
    _, columns, winners, *_, seed = cfg
    args = [exe, "--segment-replay", str(columns), str(winners), str(seed)]
    with path.open() as trace, path.with_suffix(".seg").open() as evidence, \
            path.with_suffix(".out").open("w") as dest, \
            subprocess.Popen(args, stdin=subprocess.PIPE, stdout=dest, text=True) as process:
        for step, line in enumerate(evidence, 1):
            lo = trace.readline().split(maxsplit=4)
            hi = trace.readline().split(maxsplit=4)
            if (len(lo) != 5 or len(hi) != 5 or lo[:4] != hi[:4]
                    or not lo[4].startswith("1 ") or not hi[4].startswith("2 ")):
                raise ValueError("Misaligned activity")
            predicted = activity(lo[:4] + lo[4].split())[1]
            fired, edits = decode(line, step, predicted, columns, winners)
            # Strip all scoring metadata. Negative IDs retire slots after scoring.
            process.stdin.write(lo[4])
            process.stdin.write(hi[4])
            print(*fired, *(-i-1 for i in edits), file=process.stdin)
        if trace.readline():
            raise ValueError("Missing segment records")
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, args)


def run(folder, exe, generate):
    folder.mkdir(exist_ok=True, parents=True)
    subprocess.run([exe, "--check"], check=True)
    results, pools = [], []
    for tag, cfg in STREAMS.items():
        path = folder/tag
        if generate:
            with path.open("w") as trace, path.with_suffix(".seg").open("w") as evidence:
                subprocess.run([exe, *map(str, cfg), "2", "1", "-1", "--"+schedule(tag),
                                "--segments"], stdout=trace, stderr=evidence, check=True)
        replay(path, exe, cfg)
        results.append(audit(path, tag))
        pools.extend(score(path, tag, modes=("original", "cell", "segment")))
    check_orders(folder)
    with (folder/"pool_scores.csv").open("w") as out:
        write(out, pools)
    write(sys.stdout, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("exe")
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.exe, args.generate)
