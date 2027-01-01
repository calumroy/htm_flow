"""Score traces from sequence_trace. Positions in the output start at one."""
import argparse
from collections import Counter
from pathlib import Path


def read(path):
    records = {}
    with path.open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            data, _, counts = line.partition("|")
            fields = data.split()
            key = tuple(map(int, fields[:4]))
            win, learn, pred, burst = set(), set(), set(), set()
            for field in fields[4:]:
                col, active, mask, predictive, bursting = map(int, field.split(","))
                if active:
                    win.add(col)
                if mask:
                    learn.add((col, mask))
                if predictive:
                    pred.add(col)
                if bursting:
                    burst.add(col)
            levels = dict(tuple(map(int, item.split(","))) for item in counts.split()) if "|" in line else None
            if key in records:
                raise ValueError(f"Duplicate row {key}")
            records[key] = (win, learn, pred, burst, levels)
    return records


def score(rows, layer, start, end, shared, positions=range(1, 8)):
    result = Counter()
    for epoch in range(start, end+1):
        for label in range(4):
            for pos in positions:
                win, learn, _, burst, _ = rows[epoch, label, pos, layer]
                prev, context, pred, _, levels = rows[epoch, label, pos-1, layer]
                old, old_context, *_ = rows[epoch-1, label, pos, layer]
                missing, extra = win-pred, pred-win
                result.update(steps=1, actual=len(win), predicted=len(pred), hits=len(pred & win),
                              burst=len(burst), miss=len(missing), extra=len(extra),
                              carried=len(missing & prev), changed=len(win-old),
                              same_cells=int(learn == old_context),
                              multiple=sum(m.bit_count()>1 for _, m in context))
                result["unpredicted_old"] += len((prev-win)-pred)
                result["new_hits"] += len((win-prev)&pred)
                result["new_total"] += len(win-prev)
                result["new_pred"] += len((win-prev)&pred) + len(extra)
                result["new_burst"] += len(burst-prev)
                result["continued_burst"] += len(burst&prev)
                result["clean_steps"] += int(not burst)
                result["continued_hits"] += len(win & pred & prev)
                result["winner_drift_miss"] += len(missing-old)
                result["winner_drift_extra"] += len(extra&old)
                if levels is not None:
                    result["replayed"] += 1
                    if {col for col, value in levels.items() if value >= 5} != pred:
                        raise ValueError("Recorded forecast does not match support")
                    result["extra_if_four"] += sum(v == 4 and col not in win for col, v in levels.items())
                    for col in missing:
                        result[f"miss{levels.get(col, 0)}"] += 1
                    for col in extra:
                        result[f"extra{levels[col]}"] += 1
                if pos == shared+1 and shared:
                    other, *_ = rows[epoch, label ^ 1, pos, layer]
                    _, other_cells, *_ = rows[epoch, label ^ 1, pos-1, layer]
                    if context == other_cells:
                        result["merged_extra"] += len(extra)
                        result["merged_wrong"] += len(extra & other)
                    result["branch_new"] += len(win-prev)
                    result["branch_new_hits"] += len((win-prev)&pred)
                    result["branch_miss"] += len(missing)
                    result["branch_hit"] += len(pred&win)
                    result["branch_total"] += len(win)
                    result.update(branch=1, merged=int(context == other_cells),
                                  wrong_branch=len(extra & other), branch_extra=len(extra))
    return result


def display(c):
    def pct(a, b):
        return round(100*c[a]/c[b], 2) if c[b] else None
    return [pct("new_hits", "new_pred"), pct("new_hits", "new_total"),
            pct("new_burst", "new_total"), pct("clean_steps", "steps"),
            pct("hits", "predicted"), pct("hits", "actual"), pct("burst", "actual"),
            pct("changed", "actual"), pct("same_cells", "steps")]


def check_support(c):
    if (sum(c[f"miss{i}"] for i in range(5)) != c["miss"] or
            sum(c[f"extra{i}"] for i in range(5, 9)) != c["extra"] or
            c["replayed"] != c["steps"]):
        raise ValueError("Incomplete forecast replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--train", type=int, default=200)
    args = parser.parse_args()
    print("shared layer window entry_precision entry_recall entry_burst burst_free full_precision full_recall bursting changed_winners identical_learning_sets")
    if args.train < 100:
        parser.error("Use at least 100 training passes")
    for shared in (0, 1, 3, 5):
        pair = [read(args.directory / f"{seed}_{shared}") for seed in (6301, 9221)]
        if any(len(rows) != (args.train+20)*64 for rows in pair):
            raise ValueError("Incomplete run")
        for layer in (0, 1):
            for seed, r in zip((6301, 9221), pair):
                windows = [display(score(r, layer, end-19, end, shared))
                           for end in [args.train-40, args.train-20, args.train]]
                metrics = list(zip(*windows))[:2]
                spread = (max(max(x)-min(x) for x in metrics)
                          if all(None not in x for x in metrics) else float("inf"))
                print("training", shared, seed, layer+1, windows, "spread", round(spread, 2), "unsettled" if spread > 3 else "within_3pp")
            for end in (20, 60, 100, args.train-20, args.train, args.train+20):
                c = sum((score(r, layer, max(2, end-19), end, shared) for r in pair), Counter())
                print(shared, layer+1, end, *display(c))
            check_support(c)
            print("scored", dict(c))
            for p in range(1, 8):
                c = sum((score(r, layer, args.train+1, args.train+20, shared, [p]) for r in pair), Counter())
                print("position", p+1, *display(c), c["miss"], c["extra"])


    for mode in ("fixed", "disjoint", "sparse"):
        path = args.directory / f"{mode}0"
        if path.exists():
            rows = read(path)
            if len(rows) != (args.train+20)*64:
                raise ValueError("Incomplete control")
            for layer in (0, 1):
                for end in (args.train-40, args.train-20, args.train, args.train+20):
                    c = score(rows, layer, end-19, end, 0)
                    print(mode, layer+1, end, *display(c))
                check_support(c)
                print("control", dict(c))


if __name__ == "__main__":
    main()
