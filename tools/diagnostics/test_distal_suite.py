from collections import Counter
import unittest

from distal_suite import diagnostic, result
from feedback_scores import frame


class ProbeTests(unittest.TestCase):
    def test_bus_observes_only_available_nonbursting_cells(self):
        rows = {}
        for e in range(201, 221):
            for j in range(2):
                rows[e, j, 1] = frame(1, ["0,1,0,0"])
                rows[e, j, 2] = frame(2, ["0,15,0,1" if j else "0,1,0,0"])
                rows[e, j, 3] = frame(3, ["1,1,0,0"])
        d = diagnostic(rows, 2, [0, 1], 6, 4, {}, "held")
        self.assertEqual(d, dict(sent=20, empty=20, same=0))

    def test_loss_uses_next_overlap_and_excludes_continuing_columns(self):
        rows = {(201, 0, 0): frame(0, ["0,0,1,0", "1,0,1,0", "2,1,1,0"]),
                (201, 0, 1): frame(1, ["0,1,0,0", "1,1,0,0", "2,1,0,0", "3,15,0,1"]),
                (201, 0, 2): frame(2, ["1,1,0,0"])}
        data = {(201, 0, 2, 2): [2, 3, 0, 0]}
        d = diagnostic(rows, 2, [0], 3, 1, data, "loss")
        self.assertEqual(d, dict(confirmed=2, lost=1, below_min=1, kept=1))

    def test_readout_separates_same_cell_from_boundary_carry(self):
        rows, data = {}, {}
        for e in (200, 201):
            for j in (0, 1):
                for p in range(3):
                    rows[e, j, p] = None
                    data[e, j, p, 2] = [j, 4]
        d = diagnostic(rows, 2, [0, 1], 3, 2, data, "readout")
        out = result("o", 2, Counter(), d)
        self.assertEqual(out["output_pair"], 100)
        self.assertEqual(out["output_triple"], 100)
        self.assertEqual(out["output_boundary"], 50)
        self.assertEqual(out["pool_correct"], 2)
        self.assertEqual(out["fork_precision"], "")
        self.assertEqual(out["triple"], "")
