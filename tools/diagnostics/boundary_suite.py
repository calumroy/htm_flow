"""Replay anonymised activity through passive successor banks."""
import argparse
import csv
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from feedback_scores import closest, frame
from group_suite import CASES, pct

STREAMS = {**CASES, "g": CASES["b"], "h": (*CASES["b"][:-1], 47057),
           "i": (*CASES["b"][:-1], 47057), "j": CASES["a"],
           "k": (192, 256, 8, 10, 4, 6, 23149), "l": (192, 256, 16, 10, 4, 6, 23149),
           "m": (96, 96, 6, 12, 4, 9, 17431), "n": CASES["b"], "o": (*CASES["b"][:-1], 47057),
           "p": (128, 128, 8, 16, 6, 10, 59359), "q": (144, 144, 9, 14, 6, 7, 81217)}
MIXED = set("gijklmpq")
TRAIN_ONLY = set("no")
MODES = ("original", "misses", "agreement", "credit", "history", "cell", "contextual")


def schedule(tag):
    if tag in TRAIN_ONLY:
        return "mixed-training"
    return "mixed-trace" if tag in MIXED else "ordered-trace"


def replay(path, exe, cfg):
    _, columns, winners, *_, seed = cfg
    with path.open() as source, path.with_suffix(".out").open("w") as dest:
        # Never send the presentation, identity, position or token to the learner.
        args = [exe, "--replay", str(columns), str(winners), str(seed)]
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=dest, text=True) as process:
            for row in source:
                mask = row.split(" ", 4)[4]
                if mask.startswith(("1 ", "2 ")):
                    process.stdin.write(mask)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, args)


def pool(value, old, columns, capacity):
    held, *ids = map(int, value.split(","))
    cells = set(ids)
    if (not 0 <= held <= len(ids) <= capacity or len(ids) != len(cells)
            or any(i < 0 or i >= columns*4 for i in cells) or not set(ids[:held]) <= old):
        raise ValueError("Invalid retained cells or admissions")
    return cells, held


def ending(steps, start):
    counts = Counter(c for cells in steps[start:] for c in cells)
    return {c for c, n in counts.items() if n >= 2}


def judge(t, refs, label, steps, fork, prefix):
    contexts = {j: s[fork-1] for j, s in refs.items()}
    futures = {j: ending(s, fork) for j, s in refs.items()}
    context = closest(steps[fork-1], contexts) == label
    forecast = closest(steps[fork-1], futures) == label
    recognised = closest(ending(steps, fork), futures) == label
    for key, value in dict(context=context, forecast=forecast, recognised=recognised,
                           both=forecast and recognised, joint=context and forecast and recognised,
                           empty_ref=not futures[label]).items():
        t[prefix+key] += int(value)


def presentations(path, cfg, modes=MODES):
    _, _, _, length, count, shared, _ = cfg
    totals = [Counter(), Counter()]
    with path.open() as trace, path.with_suffix(".out").open() as outputs:
        rows = (line.split() for line in trace if line.split(" ", 5)[4] != "3")
        for n in range(220 * count):
            steps = []
            for p in range(length):
                lo, hi, result = next(rows, []), next(rows, []), outputs.readline().split()
                if (lo[:4] != hi[:4] or lo[4:5] != ["1"] or hi[4:5] != ["2"]
                        or len(result) != 6+len(modes)):
                    raise ValueError("Misaligned network and pool traces")
                epoch, j, pos, token = map(int, lo[:4])
                origin = j-j%2 if 0 < p <= shared else j
                if p == 0:
                    label = j
                if (j != label or pos != p or token != origin*length+p or epoch != 1+n//count):
                    raise ValueError("Unexpected presentation")
                steps.append((lo, hi, result))
            totals[int(epoch > 200)][label] += 1
            yield epoch, label, steps
        if next(rows, None) or outputs.readline() or any(
                total != Counter({j: repeats for j in range(count)})
                for repeats, total in zip((200, 20), totals)):
            raise ValueError("Unexpected exposure count")


def sensory_state(lo):
    active = []
    for field in lo[5:]:
        col, mask, _, _ = map(int, field.split(","))
        if mask:
            active.append((col, mask))
    return tuple(active)


def score(path, tag, events=None, modes=MODES):
    cfg = STREAMS[tag]
    _, columns, capacity, length, _, shared, _ = cfg
    native = Counter()
    stats = {mode: Counter() for mode in modes}
    refs = {mode: {} for mode in modes}
    previous = {mode: set() for mode in modes}
    last = prior = state = None
    outcomes = defaultdict(Counter)
    for index, (epoch, label, rows) in enumerate(presentations(path, cfg, modes), 1):
        for p, (lo, hi, result) in enumerate(rows):
            token = int(lo[3])
            if epoch <= 200:
                outcomes[state][token] += 1
            elif not p and last != label and events is not None:
                history = outcomes.get(state, Counter())
                events.append(dict(stream=tag, epoch=epoch, presentation=index,
                                   previous=last, current=label, token=token,
                                   held=int(result[6].split(",")[0]),
                                   lower_hits=result[0], lower_errors=result[1],
                                   upper_hits=result[3], upper_errors=result[4],
                                   seen=sum(history.values()), followed=history[token],
                                   successors=" ".join(f"{k}={v}" for k, v in sorted(history.items()))))
            state = sensory_state(lo)
            if epoch < 200:
                continue
            now = frame(int(hi[3]), hi[5:])
            if epoch > 200 and p:
                added = now.winners - prior.winners
                native.update(winners=len(now.winners), bursts=len(now.bursts),
                              added=len(added), new_bursts=len(added & now.bursts),
                              hits=len(added & prior.forecast), false=len(prior.forecast-now.winners))
            prior = now
        for k, mode in enumerate(modes):
            t, steps = stats[mode], []
            for p, (_, _, result) in enumerate(rows):
                old = previous[mode]
                cells, held = pool(result[6+k], old, columns, capacity)
                steps.append(cells)
                previous[mode] = cells
                if epoch <= 200:
                    continue
                overlap = len(cells & old)
                t.update(size=len(cells), empty=int(not cells), frames=1)
                if p:
                    t.update(pair=overlap, pair_n=len(cells), within_held=held)
                    if p >= 2:
                        t.update(triple=len(cells & old & steps[-3]), triple_n=len(cells))
                elif label != last:
                    hits, errors, _, high, extra, _ = map(int, result[:6])
                    t.update(changes=1, lower=int(hits-errors > capacity//2),
                             upper=int(high-extra > capacity//2), events=int(held > 0),
                             held=held, readmitted=overlap-held, cross=overlap, cross_n=len(cells),
                             empty_start=int(not cells), old_size=len(old))
                else:
                    t.update(repeats=1, repeat_held=held, repeat_size=len(cells))
            if epoch <= 200:
                refs[mode][label] = steps
            else:
                t["trials"] += 1
                judge(t, refs[mode], label, steps, shared+1, "")
                judge(t, refs[mode], label, steps, length//2, "mid_")
        last = label
    for mode, t in stats.items():
        for key in ("changes", "events", "held", "readmitted", "repeats",
                    "repeat_held", "repeat_size", "cross", "cross_n"):
            t.setdefault(key, 0)
        yield dict(stream=tag, order=schedule(tag), mode=mode,
                   cross_pct=pct(t["cross"], t["cross_n"]), pair_pct=pct(t["pair"], t["pair_n"]),
                   triple_pct=pct(t["triple"], t["triple_n"]), size_mean=round(t["size"]/t["frames"], 2),
                   precision=pct(native["hits"], native["hits"]+native["false"]),
                   recall=pct(native["hits"], native["added"]),
                   burst_pct=pct(native["bursts"], native["winners"]), **native, **t)


def write(stream, results):
    fields = list(dict.fromkeys(key for row in results for key in row))
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", restval=0)
    writer.writeheader()
    writer.writerows(results)


def check_orders(folder):
    def window(tag, training):
        with (folder/tag).open() as trace:
            for line in trace:
                epoch, _, _, _, layer, *_ = line.split(maxsplit=5)
                if layer in ("1", "2") and (int(epoch) <= 200) == training:
                    yield line if training else line.split()[:5]

    for ordered, mixed, matched in (("b", "g", "n"), ("h", "i", "o")):
        if list(window(mixed, True)) != list(window(matched, True)):
            raise ValueError("Mixed training activity differs")
        if list(window(ordered, False)) != list(window(matched, False)):
            raise ValueError("Evaluation order differs")


def run(folder, exe, generate):
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run([exe, "--check"], check=True)
    results, events = [], []
    for tag, cfg in STREAMS.items():
        path = folder/tag
        if generate:
            order = "--" + schedule(tag)
            with path.open("w") as trace:
                subprocess.run([exe, *map(str, cfg), "3" if tag in CASES else "2", "1", "-1",
                                order], stdout=trace, check=True)
        replay(path, exe, cfg)
        results.extend(score(path, tag, events))
    check_orders(folder)
    with (folder/"switches.csv").open("w") as out:
        write(out, events)
    write(sys.stdout, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("exe")
    parser.add_argument("--generate", action="store_true", help="Run the network before replay")
    args = parser.parse_args()
    run(args.folder, args.exe, args.generate)
