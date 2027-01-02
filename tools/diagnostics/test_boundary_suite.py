import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from boundary_suite import MODES, STREAMS, judge, pool, score


class BoundaryTests(unittest.TestCase):
    def test_readmission_is_not_carry(self):
        self.assertEqual(pool("1,2,3", {2, 3}, 4, 2), ({2, 3}, 1))
        for bad in ("2,2,3", "1,3", "0,2,2", "0,2,3,4", "0,16", "1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pool(bad, {2}, 4, 2)

    def test_forecast_can_succeed_without_recognising_the_context(self):
        t = Counter()
        refs = {0: [{1}, {1}, {1}], 1: [{1}, {2}, {2}]}
        judge(t, refs, 0, refs[0], 1, "")
        self.assertEqual((t["context"], t["both"], t["joint"]), (0, 1, 0))

    def test_empty_reference_still_counts(self):
        t = Counter()
        refs = {0: [{3}, {1}, {2}]}
        judge(t, refs, 0, refs[0], 1, "")
        self.assertEqual((t["empty_ref"], t["forecast"], t["joint"]), (1, 0, 0))

    def test_repeated_labels_and_frozen_reference(self):
        # Each label occurs twice in one pass and is absent in the next.
        # The newer scoring outputs are intentionally different from training.
        cfg = (8, 2, 2, 3, 2, 0, 42)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(STREAMS, {"x": cfg}):
            path = Path(tmp)/"x"
            with path.open("w") as raw, path.with_suffix(".out").open("w") as out:
                for epoch in range(1, 221):
                    label = epoch % 2
                    cell = label if epoch <= 200 else 1-label
                    for _ in range(2):
                        for p in range(3):
                            for layer in (1, 2):
                                print(epoch, label, p, label*3+p, layer, "0,1,1,0", file=raw)
                            print("0 0 0 0 0 0", *([f"0,{cell}"]*len(MODES)), file=out)
            events = []
            row = list(score(path, "x", events))[0]
            self.assertEqual((row["changes"], row["repeats"], row["trials"]), (20, 20, 40))
            self.assertEqual((row["joint"], row["held"], row["readmitted"]), (0, 0, 1))
            self.assertEqual(len(events), 20)
            self.assertEqual(events[0]["seen"], 1199)
            with path.with_suffix(".out").open("a") as out:
                print("0", file=out)
            with self.assertRaises(ValueError):
                list(score(path, "x"))
