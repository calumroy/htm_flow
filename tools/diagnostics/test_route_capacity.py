import tempfile
import unittest
from pathlib import Path

from route_capacity import Claim, audit, capacity, last_claim


class RouteCapacityTests(unittest.TestCase):
    def test_count_only_other_cells_in_this_column(self):
        claimed = set(range(48))
        self.assertEqual(capacity(claimed, 24), (24, 6))
        claimed.remove(24)
        self.assertEqual(capacity(claimed, 24), (23, 6))
        claimed.remove(30)
        self.assertEqual(capacity(claimed, 24), (22, 5))
        claimed.difference_update(range(30, 36))
        self.assertEqual(capacity(claimed, 24), (17, 0))

    def test_common_segment_is_not_the_distinguishing_allocation(self):
        a = (((0, 0), (2, 0)), (1, 1), True)
        b = (((1, 0), (2, 0)), (1, 1), True)
        history = [(1, {0}, {0: b}), (0, {0}, {0: a})]
        events = {(i, 1): Claim(i + 1, i, i, 0, False) for i in range(3)}
        self.assertEqual(last_claim(history, 0, events), events[1, 1])

    def test_repeated_returns_do_not_count_as_fresh_allocations(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example"
            # The two routes use slots 0 and 1. The other cells acquire segments
            # before slot 1 grows again, but after the original allocation.
            edits = {2: 0, 6: 1, 10: 6, 14: 12, 18: 18, 22: 1}
            with path.open("w") as raw, path.with_suffix(".seg").open("w") as masks:
                for i in range(220 * 8):
                    step, epoch, label, pos = i + 1, i // 8 + 1, i // 4 % 2, i % 4
                    token = pos if pos in (1, 2) else 4 * label + pos
                    state = ("0,0,1,0", "0,1,0,0", "1,1,0,0", "2,1,0,0")[pos]
                    print(epoch, label, pos, token, 1, state, file=raw)
                    event = f"{label},3" if not pos else ""
                    print(step, event, f"!{edits[step]}" if step in edits else "", file=masks)
            cfg = (8, 4, 2, 4, 2, 2, 1)
            growth = audit(path, cfg)
            original = audit(path, cfg, set(edits.items()) - {(22, 1)})
            self.assertEqual(original["cases"], 38)
            self.assertEqual(original["distinct"], 1)
            self.assertEqual(original["distinct_unused_cell"], 1)
            self.assertEqual(growth["distinct_unused_cell"], 0)
            self.assertEqual(growth["distinct_other_slot"], 1)
            self.assertEqual(growth["distinct_reused_with_space"], 1)
            self.assertEqual(original["distinct_reused_with_space"], 0)


if __name__ == "__main__":
    unittest.main()
