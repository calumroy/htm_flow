"""Compare lower-layer sequence rates and test history distinctions without feedback."""

import argparse
import filecmp
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from boundary_suite import STREAMS, schedule, write
from feedback_scores import closest, frame, repeated
from segment_audit import WIDTH, activity, observations


CASES = {tag: STREAMS[tag] for tag in ("b", "n", "k", "l", "p")}
CASES.update({
    "small": (128, 128, 8, 11, 4, 5, 85513),
    "wide": (128, 256, 8, 11, 4, 5, 85513),
    "dense": (128, 256, 16, 11, 4, 5, 85513),
})


def trials(folder):
    for tag, cfg in CASES.items():
        for scale in (1, 0.5, 0.25):
            for pooling in (0, 1):
                yield folder / f"{tag}-{int(scale*100)}-{pooling}", tag, cfg, scale, pooling


def generate(exe, trial):
    path, tag, cfg, scale, pooling = trial
    order = schedule(tag) if tag in STREAMS else "mixed-trace"
    command = [exe, *map(str, cfg), "2", str(pooling), "-1", "--" + order,
               "--segments", "--lower-rate-scale", str(scale)]
    with path.open("w") as raw, path.with_suffix(".seg").open("w") as masks:
        subprocess.run(command, stdout=raw, stderr=masks, check=True)


class SegmentTrial:
    """Use only this segment's connected firing bits and its cell's outcome."""

    def __init__(self, width, validate=True, exact=False):
        self.width = width
        self.validate = validate
        self.exact = exact
        self.batch = []
        self.candidate = None
        self.accepted = False

    def matches(self, mask):
        bit, value = self.candidate
        if self.exact:
            return mask == value
        return bool(mask & bit) == value

    def flag(self, mask):
        return self.accepted and self.matches(mask)

    def observe(self, mask, hit):
        if self.accepted:
            # A fresh confirmation contradicts a proposed rejection. Stop using it.
            if self.matches(mask) and hit:
                self.candidate = None
                self.accepted = False
            return
        self.batch.append((mask, hit))
        if len(self.batch) < 2 * self.width:
            return
        if self.candidate is not None:
            # Keep the selected bit and direction fixed throughout verification.
            failed = [ok for bits, ok in self.batch if self.matches(bits)]
            kept = [ok for bits, ok in self.batch if not self.matches(bits)]
            self.accepted = (len(failed) >= 2 and not any(failed)
                             and 2 * sum(kept) - len(kept) >= 2)
            if not self.accepted:
                self.candidate = None
        else:
            self.candidate = self.select()
            self.accepted = self.candidate is not None and not self.validate
        self.batch.clear()

    def select(self):
        hits = sum(ok for _, ok in self.batch)
        misses = len(self.batch) - hits
        if min(hits, misses) < 2:
            return None
        if self.exact:
            # A candidate mask must fail more than it succeeds. The other
            # masks on the same segment must show the opposite result.
            balance = Counter()
            for mask, ok in self.batch:
                balance[mask] += 1 if ok else -1
            worst = min(balance, key=balance.get)
            if balance[worst] <= -2 and hits - misses - balance[worst] >= 2:
                return None, worst
            return None
        best, choice = 1, None
        for i in range(self.width):
            bit = 1 << i
            present = sum(1 if ok else -1 for mask, ok in self.batch if mask & bit)
            absent = hits - misses - present
            support = min(abs(present), abs(absent))
            if present * absent < 0 and support > best:
                best, choice = support, (bit, present < 0)
        return choice


def local_scores(path, cfg):
    scores = Counter()
    states = {}
    # This retrospective comparison is for the report, never for the rules.
    training_hits = set()
    for epoch, pos, _, sources, hit, _, _ in observations(path, cfg):
        if hit is None:
            continue
        group = "start" if not pos else "fork" if pos == cfg[5] + 1 else "other"
        result = "hit" if hit else "error"
        if epoch > 200:
            scores[f"{group}_{result}"] += 1
        # Do not assign a cell's success to one of several competing segments.
        if len(sources) != 1:
            continue
        slot, version, mask = sources[0]
        if epoch <= 200 and hit:
            training_hits.add(sources[0])
        elif epoch > 200 and not hit and sources[0] in training_hits:
            scores[f"{group}_same_training_hit"] += 1
        if slot not in states or states[slot][0] != version:
            states[slot] = version, {"direct": SegmentTrial(cfg[2], False),
                                     "verified": SegmentTrial(cfg[2]),
                                     "exact": SegmentTrial(cfg[2], exact=True)}
        for name, rule in states[slot][1].items():
            if epoch > 200 and rule.flag(mask):
                scores[f"{group}_{name}_{result}"] += 1
            rule.observe(mask, hit)
    return scores


def network_scores(path, cfg):
    """Score next-column entries separately from frozen upper-cell references."""
    _, _, _, length, count, shared, _ = cfg
    fork = shared + 1
    last, contexts, ends = {}, {}, {}
    totals = Counter()
    with path.open() as trace:
        for index in range(count * 220):
            upper = []
            for pos in range(length):
                for layer in (1, 2):
                    row = trace.readline().split()
                    epoch, label, p, token, depth = map(int, row[:5])
                    if (p, depth, epoch) != (pos, layer, index // count + 1):
                        raise ValueError("Unexpected trace order")
                    if layer == 1 and not pos:
                        current = label
                    origin = label - label % 2 if 0 < pos <= shared else label
                    if label != current or token != origin * length + pos:
                        raise ValueError("Inconsistent input")
                    now = frame(token, row[5:])
                    if epoch > 200:
                        before = last[layer]
                        prefix = f"l{layer}_" + ("start" if not pos else "fork" if pos == fork else "other")
                        added = now.winners - before.winners
                        values = dict(hits=len(added & before.forecast), new=len(added),
                                      false=len(before.forecast - now.winners),
                                      winners=len(now.winners), new_burst=len(added & now.bursts),
                                      continued_burst=len(now.bursts - added),
                                      retained=len(before.stable & now.stable))
                        for key, value in values.items():
                            totals[f"{prefix}_{key}"] += value
                    last[layer] = now
                upper.append(now)
                if pos == shared:
                    prediction = activity(row)[1]
            ending = repeated(upper[fork:])
            cue = upper[shared].active
            if epoch <= 200:
                contexts[label], ends[label] = cue, ending
                continue
            if len(ends) != count:
                raise ValueError("Missing reference")
            known = closest(cue, contexts) == label
            forecast = closest(cue, ends) == label
            recognised = closest(ending, ends) == label
            predicted = {divmod(cell, WIDTH) for cell in prediction}
            totals.update(trials=1, context=known, forecast=forecast, recognised=recognised,
                          predictive=closest(predicted, ends) == label, empty_ref=not ends[label],
                          joint=known and forecast and recognised)
        if trace.readline():
            raise ValueError("Unexpected extra steps")
    return totals


def score_pair(pair):
    off, on = pair
    path, tag, cfg, scale, _ = on
    # No feedback is connected. Reuse the segment audit only for identical inputs.
    if not filecmp.cmp(path.with_suffix(".seg"), off[0].with_suffix(".seg"), shallow=False):
        raise ValueError("Upper pooling changed lower segment activity")
    with path.open() as a, off[0].open() as b:
        if any(x != y for i, (x, y) in enumerate(zip(a, b)) if i % 2 == 0):
            raise ValueError("Upper pooling changed lower activity")
    local = local_scores(path, cfg)
    results = []
    for source, _, _, _, pooling in pair:
        totals = network_scores(source, cfg)
        results.append(dict(stream=tag, seed=cfg[-1], scale=scale, pooling=pooling,
                            **totals, **local))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--generate", metavar="EXE")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.generate:
        args.folder.mkdir(parents=True, exist_ok=False)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda trial: generate(args.generate, trial), trials(args.folder)))
    with ProcessPoolExecutor(args.jobs) as pool:
        runs = iter(trials(args.folder))
        rows = [row for pair in pool.map(score_pair, zip(runs, runs)) for row in pair]
    write(sys.stdout, rows)


if __name__ == "__main__":
    main()
