"""Evaluate a two-layer trace on continuous, unlabelled binary inputs."""

import argparse
import math
import random
import subprocess
import sys
from collections import Counter

from boundary_suite import write
from feedback_scores import frame


BITS = 128
SEEDS = (47363, 89179)
FAMILIES = ("scalar", "jitter", "events", "random", "motion", "merge", "fork")


def stream(family, seed):
    """Yield a scoring group and an input. Only the input goes to the network."""
    if family not in FAMILIES:
        raise ValueError("Unknown input family")
    rng = random.Random(seed)
    if family in ("merge", "fork"):
        # Use identical cues, shared inputs and order. Change only the continuation.
        patterns = [[rng.sample(range(BITS), 16) for _ in range(11)] for _ in range(6)]
        for epoch in range(120):
            order = list(range(len(patterns)))
            rng.shuffle(order)
            for label in order:
                for pos in range(11):
                    shared = 4 <= pos < 7 or (family == "merge" and pos >= 7)
                    source = label - label % 2 if shared else label
                    group = "decision" if pos == 7 else "other"
                    yield "train" if epoch < 100 else group, patterns[source][pos]
        return
    if family == "motion":
        # Two sliding windows encode horizontal and vertical position.
        # Introduce a sensor offset only after the clean training stream.
        for stage, turns in (("train", 96), ("clean", 8), ("unseen", 1), ("offset", 15)):
            for _ in range(turns):
                for i in range(24):
                    angle = 2 * math.pi * i / 24
                    x = 28 + round(21 * math.cos(angle))
                    y = 28 + round(17 * math.sin(2 * angle))
                    if stage in ("unseen", "offset"):
                        x += 1
                        y -= 1
                    yield stage, [*range(x, x + 8), *range(64 + y, 64 + y + 8)]
        return
    if family == "random":
        for i in range(3840):
            yield "train" if i < 3200 else "test", rng.sample(range(BITS), 16)
        return

    # Introduce two new paths, then return to the original pair without a reset.
    stages = (("train", 80, (0, 1)), ("before", 12, (0, 1)),
              ("interference", 60, (2, 3)), ("return", 12, (0, 1)))
    patterns = {}
    for label, length in enumerate((7, 12, 10, 9)):
        if family == "events":
            patterns[label] = [rng.sample(range(BITS), rng.choice((8, 16, 24)))
                               for _ in range(length)]
        else:
            # A sliding window encodes a scalar. Traverse each range in both directions.
            start = 4 if label < 2 else 34
            path = list(range(start, start + 70, 7))
            if label % 2:
                path.reverse()
            patterns[label] = path

    for stage, passes, labels in stages:
        order = list(labels) * passes
        rng.shuffle(order)
        for label in order:
            for value in patterns[label]:
                if family == "events":
                    yield stage, value
                else:
                    offset = value + (rng.choice((-1, 0, 1)) if family == "jitter" else 0)
                    yield stage, range(offset, offset + 16)


def encode(indices):
    bits = bytearray(b"0" * BITS)
    for i in indices:
        bits[i] = ord("1")
    return bytes(bits) + b"\n"


def measure(groups, lines):
    previous = {}
    totals = {}
    for step, group in enumerate(groups, 1):
        for layer in (1, 2):
            row = next(lines, "").split()
            if len(row) < 5 or list(map(int, row[:5])) != [0, 0, step, 0, layer]:
                raise ValueError(f"Misaligned trace at step {step}, layer {layer}")
            now = frame(0, row[5:])
            if group != "train":
                old = previous[layer]
                new = now.winners - old.winners
                totals.setdefault((group, layer), Counter()).update(
                    steps=1, winners=len(now.winners), added=len(new),
                    hits=len(new & old.forecast), false=len(old.forecast - now.winners),
                    bursts=len(new & now.bursts), continued=len(now.bursts - new),
                    stable=len(old.stable & now.stable))
            previous[layer] = now
    if next(lines, None) is not None:
        raise ValueError("Unexpected extra steps")
    return totals


def run(exe, family, seed, pooling, columns=96, winners=6):
    groups, inputs = zip(*stream(family, seed))
    args = [exe, "--input-trace", str(BITS), str(columns), str(winners), str(seed), str(pooling)]
    result = subprocess.run(args, input=b"".join(map(encode, inputs)), stdout=subprocess.PIPE,
                            check=True)
    totals = measure(groups, iter(result.stdout.decode().splitlines()))
    return [dict(family=family, seed=seed, pooling=pooling, stage=stage, layer=layer, **counts)
            for (stage, layer), counts in totals.items()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    args = parser.parse_args()
    write(sys.stdout, [row for seed in SEEDS for family in FAMILIES for pool in (0, 1)
                       for row in run(args.exe, family, seed, pool)])
