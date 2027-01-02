import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from segment_audit import audit, decode, observations


class SegmentAuditTests(unittest.TestCase):
    def test_multiple_segments_and_multiword_masks(self):
        fired, edits = decode("1 0,18446744073709551615,1 1,18446744073709551615,0 !0",
                              1, {0}, 128, 65)
        self.assertEqual(fired, {0: (1 << 65)-1, 1: (1 << 64)-1})
        self.assertEqual(edits, {0})

    def test_invalid_evidence(self):
        for line in ("2 0,7", "1 0,3", "1 0,7 0,7", "1 0,15 !200", "1 6,7",
                     "1 0,31", "1 0,15,15", "1"):
            with self.subTest(line=line), self.assertRaises(ValueError):
                decode(line, 1, {0}, 4, 4)

    def test_forecast_precedes_edit_and_outcome(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"trace"
            rows = ["0,0,1,0", "0,1,1,0", "0,1,1,0", "0,0,1,0", "0,15,0,1"]
            path.write_text("".join(f"1 0 {i} {i} 1 {r}\n" for i, r in enumerate(rows)))
            path.with_suffix(".seg").write_text("1 0,7 !0\n2 0,7\n3 0,7\n4 0,7\n5\n")
            it = observations(path, (8, 4, 4, 5, 2, 0, 42))
            seen = [next(it) for _ in range(4)]
            self.assertEqual([r[4] for r in seen], [True, None, False, None])
            self.assertEqual([r[3][0][1] for r in seen], [0, 1, 1, 1])
            with self.assertRaises(ValueError):
                next(it)

    def test_count_each_destination_once(self):
        rows = [(200, 1, 0, [(2, 1, 7)], True),
                (201, 1, 0, [(0, 1, 7)], True),
                (201, 1, 0, [(0, 1, 7), (1, 1, 7)], False),
                (201, 0, 0, [(0, 1, 15)], False),
                (201, 0, 0, [(0, 2, 7)], False),
                (201, 1, 0, [(2, 1, 7)], False)]
        with patch("segment_audit.observations", return_value=[(*r, None, 0) for r in rows]):
            t = audit(None, "a")
        self.assertEqual((t["false"], t["multiple"], t["mixed_cell"]), (4, 1, 4))
        self.assertEqual((t["mixed_segment"], t["same_mask"]), (2, 1))
        self.assertEqual((t["single_false"], t["single_same_mask"]), (3, 0))

    def test_same_activity_can_lead_to_different_inputs(self):
        key = [(0, 2, 7)]
        rows = [(201, 1, 0, key, False, frozenset({3}), 1),
                (202, 0, 0, key, True, frozenset({3}), 2),
                (202, 1, 0, key, False, frozenset({3}), 2),
                (202, 2, 0, key, False, None, 2)]
        with patch("segment_audit.observations", return_value=rows):
            t = audit(None, "a")
        self.assertEqual((t["single_same_mask"], t["same_active"]), (3, 2))
        self.assertEqual((t["same_active_same_input"], t["same_active_other_input"]), (1, 1))
