"""Check temporal groups separately from the receiving layer's actual winners."""
import argparse
import csv
import subprocess
import sys
from collections import Counter
from pathlib import Path

from distal_suite import STREAMS, side_data
from feedback_scores import closest, read, measure

CASES = {**STREAMS, "e": (192, 192, 12, 10, 4, 6, 3187),
         "f": (256, 192, 8, 7, 4, 0, 7193)}
OPTIONS = {"off": "", "": "", "r": "--carry", "g": "--groups",
           "p": "--groups-compete", "v": "--groups-bus", "u": "--carry-bus"}


def output_scores(masks, labels, fork, end):
    # Score the same cells at the same instant as the earlier distal study.
    ref = end - 20
    refs = {j: masks[ref, j, fork-1] for j in labels}
    length = max(p for _, _, p in masks) + 1

    def ending(epoch, label):
        counts = Counter(cell for pos in range(fork, length) for cell in masks[epoch, label, pos])
        return {cell for cell, n in counts.items() if n > 1}

    futures = {j: ending(ref, j) for j in labels}
    prior, older = set(), set()
    last = None
    t = Counter()
    for (e, j, p), cells in masks.items():
        if e > end:
            break
        if e > ref:
            t.update(size=len(cells), empty=int(not cells), frames=1)
            if p:
                t.update(pair=len(cells & prior), pair_n=len(cells))
            elif j != last:
                t.update(cross=len(cells & prior), cross_n=len(cells), changes=1)
            if p >= 2:
                t.update(three=len(cells & prior & older), three_n=len(cells))
            if p == fork-1:
                forecast = closest(cells, futures) == j
                recognised = closest(ending(e, j), futures) == j
                t.update(future=int(forecast), recognised=int(recognised),
                         both=int(forecast and recognised), reference=int(bool(futures[j])),
                         context=int(closest(cells, refs) == j), trials=1,
                         same=int(cells == masks[e, j ^ 1, p]))
        last, older, prior = j, prior, cells
    return t


def pct(n, d):
    return round(100*n/d, 2) if d else ""


def score(folder, name, control):
    cfg = CASES[name[0]]
    _, columns, capacity, length, count, shared, _ = cfg
    data, labels, width = read(folder / name)
    if len(data) != 3 or width != length or len(labels) != count:
        raise ValueError(f"Wrong dimensions in {name}")
    mode = name[1:]
    separate = mode in ("r", "g", "v", "u")
    extra = side_data(folder/(name+".probe")) if separate else {}
    if separate and len(extra) != 2 * len(data[1]):
        raise ValueError("Incomplete pool trace")
    if control is not None:
        for key, frame in control[1].items():
            other = data[1][key]
            if frame.token != other.token or frame.winners != other.winners:
                raise ValueError("Sensory inputs or winners changed")
        # Compare the raw prediction masks too. The Python scorer normally
        # reduces them to columns, which could hide a changed prediction.
        if mode in ("r", "g") and (folder/name).read_bytes() != (folder/name[0]).read_bytes():
            raise ValueError("Passive output changed sequence activity")
    results = []
    for layer, rows in data.items():
        masks = {}
        for key, frame in rows.items():
            _, j, p = key
            if frame.token != (j - j%2 if 0 < p <= shared else j)*length + p:
                raise ValueError("Unexpected stream")
            if layer > 1 and separate:
                ids = extra[(*key, layer)]
                if len(set(ids)) != len(ids) or len(ids) > capacity or any(
                        not 0 <= s < columns * 4 for s in ids):
                    raise ValueError("Invalid pool")
                masks[key] = set(ids)
            else:
                masks[key] = frame.stable
        for end in (180, 200, 220):
            t = measure(rows, labels, length, shared+1, end)
            o = output_scores(masks, labels, shared+1, end)
            mid = output_scores(masks, labels, length//2, end)
            results.append(dict(run=name, layer=layer, end=end,
                source="pool" if layer > 1 and separate else "active",
                pair_pct=pct(o["pair"], o["pair_n"]), triple_pct=pct(o["three"], o["three_n"]),
                cross_pct=pct(o["cross"], o["cross_n"]),
                mean_size=round(o["size"]/o["frames"], 2),
                context_pct=pct(o["context"], o["trials"]),
                native_pair_pct=pct(t["retained"], t["winners"]),
                native_three_pct=pct(t["triple"], t["triple_total"]),
                burst_pct=pct(t["bursts"], t["winners"]),
                new_burst_pct=pct(t["new_bursts"], t["added"]),
                precision=pct(t["hits"], t["hits"]+t["false"]),
                recall=pct(t["hits"], t["added"]),
                fork_precision=pct(t["fork_hits"], t["fork_hits"]+t["fork_false"]),
                fork_recall=pct(t["fork_hits"], t["fork_added"]),
                **{k: t[k] for k in ("hits false added bursts new_bursts winners ending_correct "
                                     "joint covers_both fork_hits fork_false fork_added "
                                     "retained triple triple_total distinct_activity").split()},
                mid_context=mid["context"], mid_future=mid["future"],
                mid_recognised=mid["recognised"], mid_both=mid["both"],
                **o))
    return data, results


def run(folder, execute):
    if execute:
        folder.mkdir(exist_ok=True, parents=True)
        subprocess.run([execute, "--check"], check=True)
    results = []
    for tag, cfg in CASES.items():
        control = None
        suffixes = ["", "off", "r", "g"]
        if tag in ("a", "b"):
            suffixes.append("p")
        if tag in ("a", "b", "d"):
            suffixes.extend(["u", "v"])
        for suffix in suffixes:
            name = tag+suffix
            if execute:
                option = OPTIONS[suffix]
                command = [execute, *map(str, cfg), "3", str(int(suffix != "off")), "-1"]
                print(name, file=sys.stderr, flush=True)
                with (folder/name).open("w") as trace, (folder/(name+".probe")).open("w") as probe:
                    subprocess.run(command + ([option] if option else []),
                                   stdout=trace, stderr=probe, check=True)
            data, scores = score(folder, name, control)
            if suffix == "":
                control = data
            results.extend(scores)
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--run", help="htm_feedback_trace executable. Omit to rescore.")
    args = parser.parse_args()
    run(args.folder, args.run)
