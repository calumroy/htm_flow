"""Compare the effect of a lower-layer allocation on the next layer."""
import argparse
import csv
import random
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from feedback_scores import frame
from input_transfer import BITS, SEEDS, encode, stream

# Dimensions of the external input diagnostic, shared by both builds.
CELLS, SLOTS = 4, 6


def cases():
    for pooling in (1, 0):
        for family in ("fork", "merge"):
            for seed in SEEDS:
                yield family, seed, pooling, 96, 6
    for columns, winners in ((96, 6), (192, 6), (192, 12)):
        yield "fork", 27059, 1, columns, winners
    for seed in (*SEEDS, 27059):
        yield "chance", seed, 1, 96, 6


def inputs(family, seed):
    if family != "chance":
        yield from stream(family, seed)
        return
    # Use an independent fair coin for each ending, retaining both the
    # original presentation order and the marginal set of possible endings.
    rng = random.Random(seed)
    patterns = [[rng.sample(range(BITS), 16) for _ in range(11)] for _ in range(6)]
    coin = random.Random(seed ^ 0xabc)
    for step, (group, bits) in enumerate(stream("fork", seed)):
        pos = step % 11
        if pos == 7:
            label, = [i for i, seq in enumerate(patterns) if seq[pos] == bits]
            ending = (label & ~1) + coin.randrange(2)
        yield group, patterns[ending][pos] if pos >= 7 else bits


def labelled(family, seed):
    # Recover identities only in the scorer. Check against the actual stream.
    rng = random.Random(seed)
    patterns = [[rng.sample(range(BITS), 16) for _ in range(11)] for _ in range(6)]
    for step, (group, bits) in enumerate(inputs(family, seed)):
        pos = step % 11
        if not pos:
            label, = [i for i, seq in enumerate(patterns) if seq[0] == bits]
        common = 4 <= pos < 7 or (family == "merge" and pos >= 7)
        if family == "chance" and pos >= 7:
            if bits not in (patterns[label][pos], patterns[label ^ 1][pos]):
                raise ValueError("Invalid ending")
        elif bits != patterns[label-label%2 if common else label][pos]:
            raise ValueError("Unexpected input order")
        yield group, label, pos


def read(files, layer, step):
    raw, detail = (f.readline().split() for f in files)
    if (list(map(int, raw[:5])) != [0, 0, step, 0, layer]
            or not detail or int(detail[0]) != step):
        raise ValueError("Incomplete or misaligned trace")
    row = frame(0, raw[5:])
    row.active = {c*CELLS+i for c, i in row.active}
    row.learn, row.alloc, row.grow, row.segments = set(), set(), set(), {}
    for item in detail[1:]:
        if item.startswith("S"):
            slot, *sources = map(int, item[1:].split(","))
            row.segments[slot] = set(sources)
        else:
            fields = {"L": row.learn, "A": row.alloc, "G": row.grow}
            fields[item[0]].add(int(item[1:]))
    if (not row.learn <= row.active or not row.alloc <= row.grow
            or {s//SLOTS//CELLS for s in row.segments} != row.forecast
            or any(not src <= row.learn for src in row.segments.values())):
        raise ValueError("Inconsistent segment evidence")
    return row


def trace(files, family, seed):
    for step, (group, label, pos) in enumerate(labelled(family, seed), 1):
        yield step, group, label, pos, [
            (read(pair, 1, step), read(pair, 2, step)) for pair in files]
    if any(f.readline() for pair in files for f in pair):
        raise ValueError("Extra trace records")


def origin(slots, allocations, label, pos):
    origins = {allocations.get(k) for k in slots}
    if origins == {(label ^ 1, pos)}:
        return "other_path"
    if not origins or None in origins:
        return "unknown"
    return "other"


def score_support(counts, high, winners, successes):
    # Classify before checking the outcome. Only single-segment forecasts
    # can be attributed to exactly one source set.
    columns = {}
    for slot in high.segments:
        columns.setdefault(slot//SLOTS//CELLS, []).append(slot)
    for col, slots in columns.items():
        if len(slots) != 1 or slots[0] not in successes:
            continue
        k = slots[0]
        src, old = high.segments[k], successes[k]
        kind = "same" if src == old else "less" if src < old else "different"
        counts[kind + "_total"] += 1
        counts[kind + "_false"] += col not in winners


def compare(files, family, seed):
    first, returns, total = {}, {}, Counter()
    counts = [Counter(other_path=0, other=0, unknown=0, prior_success=0,
                      subset=0, identical=0, same_total=0, same_false=0,
                      less_total=0, less_false=0, different_total=0,
                      different_false=0) for _ in range(2)]
    trained = [{}, {}]
    allocated, confirmed = [{}, {}], [{}, {}]
    previous = None
    for step, group, label, pos, rows in trace(files, family, seed):
        for level, (a, b) in enumerate(zip(*rows), 1):
            for field in ("alloc", "learn", "active", "winners", "segments", "forecast"):
                if getattr(a, field) != getattr(b, field):
                    first.setdefault(f"first_L{level}_{field}", step)
        if pos == 0:
            paths = [[], []]
        if pos <= 6:
            for v, row in enumerate(rows):
                paths[v].append(row[0].active)
        if pos == 6:
            if group != "train":
                for v, row in enumerate(rows):
                    peer_path = returns[label ^ 1][2][v]
                    last = max((i for i, (a, b) in enumerate(zip(paths[v], peer_path))
                                if a != b), default=-1)
                    if last < 6:
                        counts[v][f"same_tail_{6-last}"] += 1
                    for level, layer in enumerate(row):
                        peer = returns[label ^ 1][1][v][level]
                        counts[v][f"L{level+1}_shared"] += layer.active == peer.active
            if group != "train" and returns[label][0] < returns[label ^ 1][0]:
                total["returns"] += 1
                for v, row in enumerate(rows):
                    for level, layer in enumerate(row):
                        old = returns[label][1][v][level]
                        counts[v][f"L{level+1}_repeat"] += layer.active == old.active
            returns[label] = step, rows, paths
        if group == "decision":
            errors = [before[1].forecast-now[1].winners for before, now in zip(previous, rows)]
            total["decisions"] += 1
            for v, (lower, upper) in enumerate(rows):
                c = counts[v]
                low, high = previous[v]
                score_support(c, high, upper.winners, trained[v])
                new = upper.winners-high.winners
                extra = errors[v]-errors[1-v]
                c.update(hits=len(new & high.forecast), added=len(new),
                         lower_hits=len((lower.winners-low.winners) & low.forecast),
                         lower_added=len(lower.winners-low.winners),
                         new_bursts=len(new & upper.bursts), false=len(errors[v]),
                         unique_errors=len(extra),
                         changed_forecast=len(extra-previous[1-v][1].forecast))
                if extra and v and "first_extra" not in first:
                    first["first_extra"] = step
                    first["extra_columns"] = " ".join(map(str, sorted(extra)))
                    first["extra_slots"] = " ".join(str(k) for k in high.segments
                                                     if k//SLOTS//CELLS in extra)
                for col in extra:
                    slots = [k for k in high.segments if k//SLOTS//CELLS == col]
                    c[origin(slots, allocated[v], label, pos)] += 1
                    # Count each false column once. A previous success requires
                    # the exact destination cell on the competing path.
                    prior = [(high.segments[k], confirmed[v][k, label ^ 1])
                             for k in slots if (k, label ^ 1) in confirmed[v]]
                    c["prior_success"] += bool(prior)
                    c["subset"] += any(src < old for src, old in prior)
                    c["identical"] += any(src == old for src, old in prior)
        for v, (_, upper) in enumerate(rows):
            if previous is not None and (group == "train" or pos == 7):
                high = previous[v][1]
                for slot, sources in high.segments.items():
                    cell = slot//SLOTS
                    col = cell//CELLS
                    if (cell in upper.active and col not in high.winners
                            and col not in upper.bursts and slot not in high.grow):
                        if group == "train":
                            trained[v][slot] = sources
                        if pos == 7:
                            confirmed[v][slot, label] = sources
            for k in upper.grow:
                trained[v].pop(k, None)
                for j in range(6):
                    confirmed[v].pop((k, j), None)
            for k in upper.alloc:
                allocated[v][k] = label, pos
        previous = rows
    return [dict(mode=mode, **total, **c, **first)
            for mode, c in zip(("original", "protect"), counts)]


def generate(exe, paths, case):
    family, seed, pooling, columns, winners = case
    data = b"".join(encode(bits) for _, bits in inputs(family, seed))
    for path, mode in zip(paths, ("--input-trace", "--protect-trace")):
        with path.open("wb") as raw, path.with_suffix(".seg").open("wb") as detail:
            subprocess.run([exe, mode, *map(str, (BITS, columns, winners, seed, pooling))],
                           input=data, stdout=raw, stderr=detail, check=True)


def exchange(exe, paths, case, step):
    """Replace the current presentation up to the forecast, in both directions."""
    family, seed, pooling, columns, winners = case
    pos = next(pos for i, (_, _, pos) in enumerate(labelled(family, seed), 1) if i == step)
    start = step - pos - 1  # Zero-based index of the first cue.
    if pos < 1:
        raise ValueError("No lead-in to exchange")
    signals, records = [], []
    for path in paths:
        with path.open() as trace:
            rows = [trace.readline() for _ in range(2*step)]
        records.append(rows[1::2])
        data = []
        for line in rows[::2]:
            bits = bytearray(b"0" * (columns*CELLS))
            for col, cell in frame(0, line.split()[5:]).active:
                bits[col*CELLS+cell] = 49
            data.append(bits+b"\n")
        signals.append(data)
    results = []
    for v, own in enumerate(signals):
        other = signals[1-v]
        swapped = own[:start]+other[start:step-1]+own[step-1:]
        args = [exe, "--upper-trace", *map(str, (BITS, columns, winners, seed, pooling))]
        output = subprocess.run(args, input=b"".join(swapped), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, check=True)
        after = output.stdout.decode().splitlines(keepends=True)[1::2]
        if len(after) != step or after[:start] != records[v][:start]:
            raise ValueError("Upper replay diverged before the intervention")
        pred = frame(0, after[-2].split()[5:]).forecast
        target = frame(0, after[-1].split()[5:]).winners
        results.append(dict(changed_inputs=sum(x != y for x, y in zip(own, swapped)),
                            swapped_false=len(pred-target),
                            unchanged_decision=int(after[-2:] == records[v][-2:])))
    return results


def run(folder, exe, swap=None):
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for case in cases():
        family, seed, pooling, columns, winners = case
        paths = [folder/("_".join(map(str, (*case, v)))) for v in (0, 1)]
        if exe:
            generate(exe, paths, case)
        with ExitStack() as stack:
            pairs = [(stack.enter_context(p.open()), stack.enter_context(p.with_suffix(".seg").open()))
                     for p in paths]
            rows = compare(pairs, family, seed)
        if swap and case == next(cases()) and "first_extra" in rows[0]:
            for row, check in zip(rows, exchange(swap, paths, case, rows[0]["first_extra"])):
                row.update(check)
        for row in rows:
            results.append(dict(family=family, seed=seed, pooling=pooling,
                                columns=columns, winners=winners, **row))
    fields = list(dict.fromkeys(k for row in results for k in row))
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--generate", metavar="PATCHED_EXECUTABLE")
    parser.add_argument("--swap", metavar="PATCHED_EXECUTABLE",
                        help="Replay the first pair with exchanged lead-ins")
    options = parser.parse_args()
    run(options.folder, options.generate, options.swap)
