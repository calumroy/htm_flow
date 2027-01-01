"""Run htm_pool_suite and fail when a learning requirement is missed."""

import argparse
import pathlib
import subprocess
import sys
import time
from collections import Counter

# These are acceptance targets, never passed to the network.
CASES = [
    (64, 96, 6, 6, 4, 0, 0, 0, 3413),
    (128, 128, 8, 8, 4, 0, 0, 0, 6301),
    (128, 128, 8, 8, 4, 5, 0, 0, 6301),
    (128, 256, 8, 8, 4, 5, 0, 0, 6301),
    (128, 256, 16, 8, 4, 5, 0, 0, 6301),
    (256, 192, 12, 10, 6, 6, 1, 0, 8101),
    (256, 192, 12, 10, 6, 6, 1, 1, 8101),
    (512, 384, 24, 16, 8, 10, 0, 0, 10949),
]


def parse(text):
    header, *rows = text.strip().splitlines()
    fields = header.split()
    cases = {}
    for line in rows:
        values = list(map(int, line.split()))
        if len(fields) != len(values) or tuple(values[:10]) in cases:
            raise ValueError("Malformed or duplicate case")
        row = dict(zip(fields, values))
        if "added" not in row:
            raise ValueError("Legacy results lack entry counts. Rerun htm_pool_suite.")
        if (row["added"] + row["retained"] != row["actual"]
                or row["found"] > min(row["added"], row["hits"])
                or row["hits"] - row["found"] > row["retained"]
                or row["false_alarms"] != row["predicted"] - row["hits"]
                or row["new_bursts"] + row["continued_bursts"] != row["bursts"]
                or row["new_bursts"] > row["added"] or row["continued_bursts"] > row["retained"]
                or row["burst_free"] > row["transitions"]
                or row["transitions"] != row["words"] - row["trials"]
                or not row["active_joint"] <= row["active_forecast"] <= row["trials"]
                or row["trials"] != row["patterns"] * 5 or row["words"] != row["trials"] * row["length"]
                or min(values) < 0 or row["actual"] != row["within"]
                or row["hits"] > min(row["actual"], row["predicted"])
                or row["joint"] > min(row["recognised"], row["forecast"])
                or row["forecast"] > row["guesses"] or row["guesses"] > row["trials"]
                or not row["recognised"] <= row["nonempty"] <= row["trials"]):
            raise ValueError("Invalid counts")
        cases[tuple(values[:10])] = row
    if set(cases) != {(*case, p) for case in CASES for p in (0, 1)}:
        raise ValueError("Expected all paired cases")
    return cases


def ratio(row, num, den):
    return row[num] / row[den] if row[den] else 0


def failures(on, off):
    opportunities = on["found"] + on["false_alarms"]
    tests = {
        "sensory control": on["spatial"] == off["spatial"],
        "spatial recall": ratio(on, "spatial", "words") >= .9,
        "entry precision": opportunities > 0 and on["found"] / opportunities >= .8,
        "entry recall": ratio(on, "found", "added") >= .8,
        "entry bursts": ratio(on, "new_bursts", "added") <= .1,
        "bursts": ratio(on, "bursts", "actual") <= .1,
        "retention": ratio(on, "retained", "within") > max(
            ratio(off, "retained", "within"), ratio(on, "across", "boundaries")),
        "pool recognition": ratio(on, "recognised", "trials") >= .9,
        "joint forecast": ratio(on, "joint", "trials") >= .8,
        "active cell forecast": ratio(on, "active_joint", "trials") >= .8,
        "active cell control": on["active_joint"] >= off["active_joint"],
        "pool control": on["joint"] >= off["joint"] and on["recognised"] >= off["recognised"],
    }
    return [key for key, passed in tests.items() if not passed]


def check(cases):
    failed = 0
    for case in CASES:
        bad = failures(cases[case + (1,)], cases[case + (0,)])
        print(case, ", ".join(bad) or "PASS")
        failed += bool(bad)
    for p in (0, 1):
        totals = Counter()
        for case in CASES:
            totals.update(cases[case + (p,)])
        print("on" if p else "off", dict(list(totals.items())[10:]))
    return int(failed > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--results", type=pathlib.Path)
    source.add_argument("--run")
    args = parser.parse_args()
    if args.run:
        start = time.monotonic()
        text = subprocess.check_output([args.run], text=True)
        print(text)
        print("elapsed seconds", round(time.monotonic() - start, 2))
    else:
        text = args.results.read_text()
    sys.exit(check(parse(text)))
