"""Check sequence capacity when a distinguishing route grew in layer one."""

import argparse
import sys
from collections import Counter, defaultdict, deque
from itertools import zip_longest
from pathlib import Path
from typing import NamedTuple

from boundary_suite import write
from cell_routes import Replay, compare
from local_history import trials
from segment_audit import SLOTS, WIDTH, activity, decode


class Claim(NamedTuple):
    step: int
    slot: int
    occupied: int
    least_other: int
    reused: bool


def capacity(claimed, slot):
    cell = slot // SLOTS
    first = cell - cell % WIDTH
    counts = [sum(i * SLOTS + j in claimed for j in range(SLOTS))
              for i in range(first, first + WIDTH)]
    alternatives = [n for i, n in enumerate(counts, first) if i != cell]
    return sum(counts), min(alternatives)


def last_claim(history, cell, growth):
    # The two most recent records hold B and the returning A.
    routes = []
    for _, _, records in history:
        route, generations, _ = records[cell]
        routes.append({s: v for (s, _), v in zip(route, generations)})
    left, right = routes
    # Ignore slots that fired on both paths, even if they grew more recently.
    events = [growth[s, left[s] if s in left else right[s]] for s in left.keys() ^ right.keys()]
    if None in events:
        raise ValueError("Missing allocation for a distinguishing route")
    return max(events)


def audit(path, cfg, allocations=None):
    """Optional (step, slot) markers distinguish fresh allocations from refreshes."""
    _, columns, winners, length, count, shared, _ = cfg
    model = Replay(False)
    history = defaultdict(lambda: deque(maxlen=2))
    growth, claimed, latest = {}, set(), {}
    distinct = set()
    totals = Counter()
    step = 0
    if shared < 2:
        raise ValueError("Need at least two shared inputs")
    with path.open() as raw, path.with_suffix(".seg").open() as masks:
        lower = (row for row in map(str.split, raw) if row[4] == "1")
        for step, (row, line) in enumerate(zip_longest(lower, masks), 1):
            if not row or not line:
                raise ValueError("Truncated trace")
            epoch, label, pos, token = map(int, row[:4])
            if pos == 0:
                current = label
                candidates = []
            origin = label - label % 2 if 0 < pos <= shared else label
            if (epoch != 1 + (step - 1) // (length * count) or pos != (step - 1) % length
                    or not 0 <= label < count or label != current or token != origin * length + pos):
                raise ValueError("Unexpected presentation")
            active, predicted, bursts = activity(row)
            fired, edits = decode(line, step, predicted, columns, winners)
            _, entries = model.advance(active, bursts, fired, edits)
            for slot in edits:
                if allocations is None or (step, slot) in allocations:
                    latest[slot] = Claim(step, slot, *capacity(claimed, slot), slot in claimed)
                # Replay applies this step's edits after resolving the current forecast.
                growth[slot, model.versions[slot] + 1] = latest.get(slot)
            claimed.update(edits)
            if epoch <= 200 or pos not in (shared - 1, shared):
                continue
            h = history[label // 2, pos]
            result = compare(h, label, active, entries, Counter(), "pair")
            if pos == shared - 1:
                if result and result[0] == "pair":
                    candidates = [last_claim(h, cell, growth) for cell in result[2]]
            elif candidates and result and result[:2] == ("pair", True):
                totals["cases"] += 1
                totals["cells"] += len(candidates)
                totals["full"] += sum(c.occupied == WIDTH * SLOTS for c in candidates)
                totals["other_slot"] += sum(c.least_other < SLOTS for c in candidates)
                totals["unused_cell"] += sum(c.least_other == 0 for c in candidates)
                distinct.update(candidates)
    if step != count * length * 220:
        raise ValueError("Incomplete trace")
    totals["distinct"] = len(distinct)
    totals["distinct_other_slot"] = sum(c.least_other < SLOTS for c in distinct)
    totals["distinct_unused_cell"] = sum(c.least_other == 0 for c in distinct)
    totals["distinct_reused_with_space"] = sum(c.reused and c.least_other < SLOTS for c in distinct)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--allocations", type=Path,
                        help="Directory of <stream>.alloc files: step and flat slot per new segment")
    args = parser.parse_args()
    rows = []
    for path, tag, cfg, scale, pool in trials(args.folder):
        if scale != 1 or not pool:
            continue
        markers = None
        if args.allocations:
            source = args.allocations / f"{tag}.alloc"
            if not source.exists():
                continue
            with source.open() as lines:
                markers = {tuple(map(int, line.split()[:2])) for line in lines}
        rows.append(dict(stream=tag, **audit(path, cfg, markers)))
    if not rows:
        parser.error("No matching traces")
    write(sys.stdout, rows)
