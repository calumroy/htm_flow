import unittest

from group_suite import output_scores, pct


class GroupScores(unittest.TestCase):
    def test_boundary_uses_changes_and_excludes_same_pattern_replay(self):
        rows = {}
        for e, order in [(200, (0, 1)), (201, (1, 0))]:
            for j in order:
                for p in range(4):
                    rows[e, j, p] = {4, j}
        counts = output_scores(rows, [0, 1], 2, 220)
        self.assertEqual(counts['changes'], 1)
        self.assertEqual(counts['cross'], 1)
        self.assertEqual(counts['cross_n'], 2)
        self.assertEqual(counts['three'], 8)
        self.assertEqual(counts['both'], 2)

    def test_forecast_precedes_ending_and_must_be_confirmed(self):
        masks = {(e, j, p): {j if e == 200 or p < 2 else 1-j}
                 for e in (200, 201) for j in range(2) for p in range(4)}
        counts = output_scores(masks, [0, 1], 2, 220)
        self.assertEqual(counts['context'], 2)
        self.assertEqual(counts['future'], 2)
        self.assertEqual(counts['recognised'], 0)
        self.assertEqual(counts['both'], 0)

    def test_empty_and_static_output_never_score_a_correct_ending(self):
        for cells in (set(), {2}):
            masks = {(e, j, p): cells for e in (200, 201) for j in range(2) for p in range(4)}
            counts = output_scores(masks, [0, 1], 2, 220)
            self.assertEqual(counts['both'], 0)
            self.assertEqual(counts['trials'], 2)
            self.assertEqual(counts['context'], 0)
            self.assertEqual(counts['same'], 2)
        self.assertEqual(pct(0, 0), "")
