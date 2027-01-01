import unittest
from sequence_scores import score, display


def transition(predicted, winners="BCD", bursts=""):
    # ABC is followed by BCD. Only D is a new feature.
    rows = {}
    for label in range(4):
        for epoch in (1, 2):
            rows[epoch, label, 0, 0] = set("ABC"), set(), set(predicted), set(), None
            rows[epoch, label, 1, 0] = set(winners), set(), set(), set(bursts), None
    return score(rows, 0, 2, 2, 0, [1])


class RecognitionTests(unittest.TestCase):
    def test_one_new_feature(self):
        self.assertEqual(display(transition("D"))[:6], [100, 100, 0, 100, 100, 33.33])

    def test_forecast_of_dropped_column_still_costs_precision(self):
        self.assertEqual(display(transition("ABD"))[:2], [50, 100])

    def test_no_entries_cannot_supply_evidence(self):
        self.assertEqual(display(transition("ABC", "ABC"))[:3], [None, None, None])

    def test_carried_burst_is_visible(self):
        self.assertEqual(display(transition("D", bursts="B"))[:4], [100, 100, 0, 0])
        self.assertEqual(display(transition("", bursts="D"))[:4], [None, 0, 100, 0])
