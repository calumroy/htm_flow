"""Run or rescore the paired binary feedback experiments."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

from feedback_scores import score

# bits, columns, winners, length, patterns, shared steps, random seed
A = (128, 128, 8, 8, 4, 5, 6301)
B = (96, 96, 6, 12, 2, 9, 17431)
THREE = [(3, 0, 0), (3, 1, 0), (3, 1, 1), (3, 1, 2), (3, 0, 2)]
# Each triple is depth, temporal pooling in upper layers, feedback links.
PLANS = {
    "a": (A, [], [(2, 0, -1), (2, 1, -1), (2, 1, 0), (2, 1, 1)] + THREE),
    "b": (B, [], THREE),
    "i": (A, ["--interleave"], [(3, 1, i) for i in (0, 1, 2)]),
    "j": (B, ["--interleave"], [(3, 1, i) for i in (0, 2)]),
    "s": (A, ["--staged"], [(3, 1, 2)]),
    "p": (A, ["--persistent"], [(3, 1, i) for i in (1, 2)]),
    "q": (B, ["--persistent"], [(3, 1, 2)]),
}


def cases():
    for group, (config, flags, variants) in PLANS.items():
        for variant in variants:
            name = group + "-" + "_".join(map(str, variant))
            yield name, [*map(str, config + variant), *flags]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--run", help="Path to htm_feedback_trace. Omit to rescore saved runs.")
    args = parser.parse_args()
    if args.run:
        args.directory.mkdir(exist_ok=True, parents=True)
        subprocess.run([args.run, "--check"], check=True)
    results = []
    for name, options in cases():
        path = args.directory / name
        if args.run:
            print(name, file=sys.stderr, flush=True)
            temporary = path.with_suffix(".part")
            with temporary.open("w") as stream:
                subprocess.run([args.run, *options], stdout=stream, check=True)
            temporary.replace(path)
        rows = list(score(path))
        if len(rows) != 3 * int(options[7]) or any(
            row["inputs"] != 20 * int(options[3]) * int(options[4]) for row in rows
        ):
            raise ValueError(f"Wrong run dimensions in {path}")
        results.extend(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
