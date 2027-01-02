"""Score active-cell feedback traces. No learned state is updated here."""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Frame:
    token: int
    winners: set
    active: set
    stable: set
    forecast: set
    bursts: set


def frame(token, fields):
    winners, active, stable, forecast, bursts = set(), set(), set(), set(), set()
    for item in fields:
        col, mask, pred, burst = map(int, item.split(","))
        if mask:
            winners.add(col)
            cells = {(col, i) for i in range(mask.bit_length()) if mask & (1 << i)}
            active.update(cells)
            if not burst:
                stable.update(cells)
        if pred:
            forecast.add(col)
        if burst:
            bursts.add(col)
    if not bursts <= winners:
        raise ValueError("Burst outside active columns")
    return Frame(token, winners, active, stable, forecast, bursts)


def closest(query, refs):
    # Compare Dice scores by cross multiplication. Abstain on empty sets and ties.
    best, denom, choice = 0, 1, None
    for label, ref in refs.items():
        hits = len(query & ref)
        size = len(query) + len(ref)
        if hits * denom > best * size:
            best, denom, choice = hits, size, label
        elif hits and hits * denom == best * size:
            choice = None
    return choice


def repeated(rows):
    return set().union(*(a.stable & b.stable for a, b in zip(rows, rows[1:])))


def read(path):
    data = defaultdict(dict)
    with path.open() as stream:
        for line in stream:
            raw = line.split()
            epoch, label, pos, token, layer = map(int, raw[:5])
            key = epoch, label, pos
            if key in data[layer]:
                raise ValueError("Duplicate step")
            data[layer][key] = frame(token, raw[5:])
    if set(data) not in ({1, 2}, {1, 2, 3}):
        raise ValueError("Expected two or three layers")
    order = list(data[1])
    labels = set(k[1] for k in order)
    length = max(k[2] for k in order)+1
    if labels != set(range(len(labels))) or len(labels) % 2:
        raise ValueError("Expected paired sequences")
    expected = {(e, j, p) for e in range(141, 221) for j in labels for p in range(length)}
    if any(list(rows) != order or rows.keys() != expected for rows in data.values()):
        raise ValueError("Incomplete or mismatched trace")
    for index, (epoch, label, pos) in enumerate(order):
        if (epoch != 141 + index // (length*len(labels)) or pos != index % length or
                (pos and label != order[index-1][1])):
            raise ValueError("Non-contiguous sequence")
    return data, sorted(labels), length


def columns(cells):
    # Several accurately predicted cells may be active within one column.
    return len({col for col, _ in cells})


def available(rows, epoch, label, fork):
    # The receiver forecasts at fork-1. Its upper input is one step older.
    # A new generator sequence never resets activity in the running stack.
    if fork < 3:
        return None
    latest = rows[epoch, label, fork-2].active
    older = rows[epoch, label, fork-3].active
    full = {c for c, count in Counter(c for c, _ in latest).items() if count == 4}
    full.update(c for c, count in Counter(c for c, _ in older).items() if count == 4)
    return latest, {cell for cell in latest & older if cell[0] not in full}


def measure(rows, labels, length, fork, end):
    # References are fixed once per window. Pass 200 supplies the test references.
    ref = end-20
    prefix, endings, token_refs, last_shared = {}, {}, {}, {}
    for j in labels:
        prefix[j] = repeated([rows[ref, j, p] for p in range(1, fork)])
        last_shared[j] = rows[ref, j, fork-1].active
        endings[j] = rows[ref, j, fork].winners
        for p in range(length):
            f = rows[ref, j, p]
            token_refs[f.token] = f.winners
    source_refs = [dict(), dict()]
    if fork >= 3:
        for j in labels:
            for refs, cells in zip(source_refs, available(rows, ref, j, fork)):
                refs[j] = cells
    totals = Counter(paired_entries=0, covers_both=0)
    activity = set()
    previous = older = None
    for (epoch, label, pos), now in rows.items():
        if epoch > end:
            break
        if epoch > ref:
            activity.add(frozenset(now.active))
            totals.update(inputs=1, active_bits=len(now.active), token_correct=int(closest(now.winners, token_refs) == now.token))
            kept = now.stable & previous.stable
            if pos == 0:
                totals.update(boundary=len(now.winners), across=columns(kept))
            else:
                # A previously active column may persist without an explicit prediction.
                added = now.winners - previous.winners
                hits = added & previous.forecast
                extra = previous.forecast - now.winners
                totals.update(steps=1, winners=len(now.winners), added=len(added), hits=len(hits),
                              false=len(extra), bursts=len(now.bursts), new_bursts=len(now.bursts & added),
                              retained=columns(kept), stable_cells=len(now.stable),
                              clean=int(not now.bursts))
                if pos >= 2:
                    totals.update(triple=columns(kept & older.stable), triple_total=len(now.winners))
                if pos == fork:
                    alt = rows[epoch, label ^ 1, pos]
                    rival_previous = rows[epoch, label ^ 1, pos-1]
                    rival_added = alt.winners - rival_previous.winners
                    if added and rival_added:
                        totals["paired_entries"] += 1
                        totals["covers_both"] += int((added | rival_added) <= previous.forecast)
                    totals["same_forecast"] += int(previous.forecast == rival_previous.forecast)
                    source = available(rows, epoch, label, fork)
                    if source is not None:
                        raw, held = source
                        for name, cells, refs in zip(("raw", "held"), source, source_refs):
                            guess = closest(cells, refs)
                            totals[name + "_correct"] += int(guess == label)
                            totals[name + "_abstain"] += int(guess is None)
                        rival, rival_held = available(rows, epoch, label ^ 1, fork)
                        totals.update(source_trials=1, raw_bits=len(raw), held_bits=len(held),
                                      held_empty=int(not held), raw_equal=int(raw == rival),
                                      held_equal=int(held == rival_held))
                    forecast = closest(previous.forecast, endings)
                    context = closest(previous.active, prefix)
                    actual = closest(now.winners, endings)
                    totals.update(trials=1, fork_hits=len(hits), fork_added=len(added),
                                  fork_false=len(extra), wrong_path=len(extra & alt.winners),
                                  prefix_correct=int(context == label),
                                  state_correct=int(closest(previous.active, last_shared) == label),
                                  ending_correct=int(forecast == label),
                                  prefix_abstain=int(context is None),
                                  forecast_abstain=int(forecast is None),
                                  actual_correct=int(actual == label),
                                  joint=int(forecast == actual == label),
                                  chain=int(context == forecast == actual == label),
                                  nonempty=int(bool(prefix[label])),
                                  merged=int(previous.active == rival_previous.active))
        older, previous = previous, now
    totals["distinct_activity"] = len(activity)
    return totals


def score(path):
    data, labels, length = read(path)
    shared = [p for p in range(length) if data[1][200, 0, p].token == data[1][200, 1, p].token]
    if shared != list(range(1, len(shared)+1)) or len(shared) > length-2:
        raise ValueError("Unexpected shared positions")
    fork = len(shared)+1
    for layer, rows in data.items():
        for (e, label, pos), f in rows.items():
            origin = label - label % 2 if 0 < pos < fork else label
            if f.token != origin*length + pos:
                raise ValueError("Unexpected token identity")
        for end in (180, 200, 220):
            c = measure(rows, labels, length, fork, end)
            out = dict(run=path.name, layer=layer, end=end)
            def pct(n, d):
                return round(100*n/d, 2) if d else ""
            out.update(precision=pct(c["hits"], c["hits"]+c["false"]),
                       recall=pct(c["hits"], c["added"]), burst_pct=pct(c["bursts"], c["winners"]),
                       clean_pct=pct(c["clean"], c["steps"]),
                       retain_pct=pct(c["retained"], c["winners"]),
                       triple_pct=pct(c["triple"], c["triple_total"]),
                       boundary_pct=pct(c["across"], c["boundary"]),
                       fork_precision=pct(c["fork_hits"], c["fork_hits"]+c["fork_false"]),
                       fork_recall=pct(c["fork_hits"], c["fork_added"]),
                       token_pct=pct(c["token_correct"], c["inputs"]))
            yield {**out, **c}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    writer = None
    for path in parser.parse_args().files:
        for row in score(path):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
