"""Test what one cell can retain about its incoming segments on recorded activity."""

import argparse
import sys
from collections import Counter, OrderedDict, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path

from boundary_suite import write
from local_history import trials
from segment_audit import SLOTS, WIDTH, activity, decode


class Cell:
    """Keep one bounded record per observed combination, not one per sequence."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.records = OrderedDict()

    def inspect(self, route):
        # A route is the set of segments that fired together. Credit it once.
        streak = self.records.get(route, 0)
        best = max(self.records.values(), default=0)
        return streak >= 2, streak <= -2 and best >= 2, streak <= -4 and best >= 4

    def resolve(self, route, hit):
        if hit is None:
            return
        old = self.records.pop(route, 0)
        self.records[route] = min(4, max(old, 0) + 1) if hit else max(-4, min(old, 0) - 1)
        if len(self.records) > self.capacity:
            self.records.popitem(last=False)

    def retire(self, slot):
        for route in list(self.records):
            if any(index == slot for index, _ in route):
                del self.records[route]


class Replay:
    """Resolve pending evidence before retiring slots changed after prediction."""

    def __init__(self, include_masks):
        self.include_masks = include_masks
        self.cells = defaultdict(lambda: Cell(SLOTS))
        self.pending = {}
        self.edits = set()
        self.previous = set()
        self.versions = Counter()
        self.held = {}

    def advance(self, active, bursts, fired, edits):
        outcomes, entries = [], {}
        for cell, (route, decision) in self.pending.items():
            known, early, verified = decision
            col = cell // WIDTH
            hit = cell in active
            if hit and (col in self.previous or col in bursts):
                continue
            self.cells[cell].resolve(route, hit)
            outcomes.append((hit, early, verified))
            if hit:
                # Versions are for scoring across presentations only.
                entries[cell] = (route, tuple(self.versions[s] for s, _ in route), known)
        for slot in self.edits:
            self.cells[slot // SLOTS].retire(slot)
            self.versions[slot] += 1

        # Continued activity can retain a route, but cannot confirm it again.
        self.held = {cell: record for cell, record in (self.held | entries).items()
                     if cell in active and cell // WIDTH not in bursts
                     and all(slot not in self.edits for slot, _ in record[0])}

        incoming = defaultdict(list)
        for slot, mask in fired.items():
            incoming[slot // SLOTS].append((slot, mask if self.include_masks else 0))
        self.pending = {}
        for cell, sources in incoming.items():
            route = tuple(sorted(sources))
            self.pending[cell] = route, self.cells[cell].inspect(route)
        self.edits = edits
        self.previous = {c // WIDTH for c in active}
        return outcomes, entries


def compare(history, label, active, entries, totals, name):
    """Score A/B/A returns. Never send the pair, input position or label to a cell."""
    result = None
    if len(history) == 2 and history[0][0] == label:
        # A/A/A measures how often ordinary variation looks like a distinction.
        if history[1][0] == label:
            name += "_control"
        _, _, first = history[0]
        _, other_active, other = history[1]
        common = entries.keys() & other.keys()
        distinct = {c for c in common if entries[c][0] != other[c][0]}
        known = {c for c in distinct if entries[c][2] and other[c][2]}
        restored = {c for c in known if first.get(c) == entries[c]}
        result = name, active == other_active, restored
        totals[name + "_returns"] += 1
        totals[name + "_shared_cell"] += bool(common)
        totals[name + "_different"] += bool(distinct)
        totals[name + "_restored"] += bool(restored)
        if active == other_active:
            totals[name + "_same_active"] += 1
            totals[name + "_same_different"] += bool(distinct)
            totals[name + "_same_restored"] += bool(restored)
    history.append((label, active, entries))
    return result


def score(trial):
    path, tag, cfg, scale, _ = trial
    _, columns, winners, length, count, shared, seed = cfg
    models = {"slots": Replay(False), "masks": Replay(True)}
    totals = {key: Counter() for key in models}
    histories = defaultdict(lambda: deque(maxlen=2))
    last_match = {}
    step = 0
    with path.open() as raw, path.with_suffix(".seg").open() as masks:
        lower = (row for row in map(str.split, raw) if row[4] == "1")
        for step, (row, line) in enumerate(zip_longest(lower, masks), 1):
            if not row or not line:
                raise ValueError("Truncated trace")
            epoch, label, pos, token = map(int, row[:4])
            if pos == 0:
                current = label
                last_match.clear()
            origin = label - label % 2 if 0 < pos <= shared else label
            if (epoch != 1 + (step - 1) // (length * count) or pos != (step - 1) % length
                    or not 0 <= label < count or label != current or token != origin * length + pos):
                raise ValueError("Unexpected presentation")
            active, predicted, bursts = activity(row)
            fired, edits = decode(line, step, predicted, columns, winners)
            for mode, model in models.items():
                outcomes, entries = model.advance(active, bursts, fired, edits)
                if epoch <= 200:
                    continue
                t = totals[mode]
                group = "start" if not pos else "fork" if pos == shared + 1 else "other"
                for hit, early, verified in outcomes:
                    result = "_hit" if hit else "_error"
                    t[group + result] += 1
                    t[group + "_early" + result] += early
                    t[group + "_verified" + result] += verified
                if 0 < pos <= shared:
                    name = "last" if pos == shared else "first" if pos == 1 else "middle"
                    for suffix, evidence in (("", entries), ("_held", model.held)):
                        history = histories[mode, label // 2, pos, suffix]
                        result = compare(history, label, active, evidence, t, name + suffix)
                        if result is None:
                            continue
                        key, same, restored = result
                        if pos < shared and restored:
                            last_match[mode, suffix] = pos, restored
                        if pos == shared and same and (mode, suffix) in last_match:
                            earlier, cells = last_match[mode, suffix]
                            t[key + "_same_earlier"] += 1
                            t[key + "_same_one_back"] += earlier == shared - 1
                            t[key + "_same_still_active"] += bool(cells & active)
    if step != count * length * 220:
        raise ValueError("Incomplete trace")
    return [dict(stream=tag, seed=seed, scale=scale, mode=mode, **t)
            for mode, t in totals.items()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    # Upper pooling has no feedback. local_history checks both recordings agree.
    runs = (trial for trial in trials(args.folder) if trial[-1])
    with ProcessPoolExecutor(args.jobs) as pool:
        write(sys.stdout, [row for rows in pool.map(score, runs) for row in rows])
