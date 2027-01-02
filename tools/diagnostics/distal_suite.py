"""Reproduce the temporal field and distal bus experiments."""
import argparse
import csv
import subprocess
import sys
from collections import Counter
from pathlib import Path

from feedback_scores import read, closest, measure
from feedback_suite import A, B

STREAMS = {"a": A, "b": B, "c": (160, 160, 10, 9, 4, 4, 8923),
           "d": (*A[:-1], 2179)}
MODES = {"": "control", "f": "fields", "o": "readout", "r": "rank", "v": "bus",
         "h": "held", "s": "scrambled", "x": "readout-bus", "z": "scrambled-held"}


def cases(tag):
    # Retry the promising A comparison at a new seed, including its own null.
    suffixes = "hz" if tag == "d" else "forvhsx" + ("z" if tag == "a" else "")
    return [("", "loss" if tag in ("a", "b") else "control"),
            *((suffix, MODES[suffix]) for suffix in suffixes)]


def side_data(path):
    values = {}
    with path.open() as stream:
        for line in stream:
            e, j, p, layer, *ids = map(int, line.split())
            key = e, j, p, layer
            if key in values:
                raise ValueError("Duplicate probe row")
            values[key] = ids
    return values


def diagnostic(rows, layer, labels, length, fork, extra, mode):
    totals = Counter()
    if layer == 1:
        return totals
    if mode == "held":
        # At the split t, the receiver forecast at t-1 using source cells
        # active without a burst at both t-2 and t-3.
        for e in range(201, 221):
            published = {j: rows[e, j, fork-2].stable & rows[e, j, fork-3].stable
                         for j in labels}
            for j, cells in published.items():
                totals.update(sent=len(cells), empty=int(not cells),
                              same=int(cells == published[j ^ 1]))
    if mode == "loss":
        for (e, j, p), now in rows.items():
            if e <= 200 or not 0 < p < length-1:
                continue
            prev = rows[e, j, p-1]
            after = rows[e, j, p+1]
            overlaps = extra[e, j, p+1, layer]
            entrants = ((now.winners - prev.winners) & prev.forecast) - now.bursts
            kept = {col for col, _ in now.stable & after.stable}
            lost = entrants - after.winners
            totals.update(confirmed=len(entrants), lost=len(lost),
                          below_min=sum(overlaps[c] < 3 for c in lost),
                          kept=len(entrants & kept))
    if mode in ("readout", "readout-bus"):
        def output(e, j, p):
            return set(extra[e, j, p, layer])
        refs = {j: output(200, j, fork-1) for j in labels}
        previous = older = set()
        for e, j, p in rows:
            current = output(e, j, p)
            if e > 200:
                if p:
                    totals.update(pool_size=len(current), pool_pair=len(current & previous))
                else:
                    totals.update(boundary_size=len(current), cross=len(current & previous))
                if p >= 2:
                    totals.update(pool_three=len(current & previous & older), pool_denom=len(current))
                if p == fork-1:
                    totals.update(pool_correct=int(closest(current, refs) == j))
            older, previous = previous, current
    return totals


def result(name, layer, t, d):
    def pct(a, b):
        return round(100*a/b, 2) if b else ""
    return dict(run=name, layer=layer, precision=pct(t["hits"], t["hits"]+t["false"]),
                recall=pct(t["hits"], t["added"]), burst=pct(t["bursts"], t["winners"]),
                retained=pct(t["retained"], t["winners"]), boundary=pct(t["across"], t["boundary"]),
                triple=pct(t["triple"], t["triple_total"]),
                fork_precision=pct(t["fork_hits"], t["fork_hits"]+t["fork_false"]),
                fork_recall=pct(t["fork_hits"], t["fork_added"]),
                token_pct=pct(t["token_correct"], t["inputs"]),
                output_pair=pct(d["pool_pair"], d["pool_size"]),
                output_boundary=pct(d["cross"], d["boundary_size"]),
                output_triple=pct(d["pool_three"], d["pool_denom"]),
                retained_count=t["retained"], triple_count=t["triple"],
                **{k: t[k] for k in ("trials state_correct ending_correct joint chain paired_entries "
                                     "covers_both same_forecast fork_hits fork_false fork_added "
                                     "winners bursts added hits false distinct_activity triple_total "
                                     "across inputs token_correct steps").split()},
                **{k: d.get(k, "") for k in "confirmed lost below_min kept pool_size pool_pair boundary_size cross pool_three pool_denom pool_correct sent empty same".split()})


def evaluate(folder, execute=None):
    for tag, config in STREAMS.items():
        bits, columns, winners, length, patterns, shared, seed = config
        control = None
        for suffix, mode in cases(tag):
            name = tag + suffix
            path, extra = folder/name, folder/(name+".probe")
            if execute:
                flags = [] if mode == "control" else ["--"+mode]
                print(name, file=sys.stderr, flush=True)
                with path.open("w") as trace, extra.open("w") as probe:
                    subprocess.run([execute, *map(str, config), "3", "1", "-1", *flags],
                                   stdout=trace, stderr=probe, check=True)
            data, labels, width = read(path)
            if len(data) != 3 or width != length or len(labels) != patterns:
                raise ValueError(f"Wrong dimensions in {name}")
            for rows in data.values():
                for (_, j, p), frame in rows.items():
                    origin = j - j % 2 if 0 < p <= shared else j
                    if frame.token != origin * length + p:
                        raise ValueError(f"Wrong shared context in {name}")
            sensory = [(key, frame.token, frame.winners) for key, frame in data[1].items()]
            if not suffix:
                control = sensory
            if sensory != control:
                raise ValueError(f"Layer 1 spatial winners changed in {name}")
            evidence = side_data(extra) if mode in ("loss", "readout", "readout-bus") else {}
            for layer, rows in data.items():
                counts = measure(rows, labels, length, shared+1, 220)
                diag = diagnostic(rows, layer, labels, length, shared+1, evidence, mode)
                yield result(name, layer, counts, diag)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--run", help="Path to htm_feedback_trace. Omit to rescore traces.")
    args = parser.parse_args()
    if args.run:
        args.folder.mkdir(exist_ok=True, parents=True)
        subprocess.run([args.run, "--check"], check=True)
    rows = list(evaluate(args.folder, args.run))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
