import unittest

from check_pools import failures, parse


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.on = dict(spatial=100, words=100, hits=90, predicted=100, actual=100,
                       bursts=5, retained=45, within=100, across=5, boundaries=20,
                       recognised=20, trials=20, joint=16, active_joint=16,
                       found=52, added=55, false_alarms=10, new_bursts=3)
        self.off = dict(self.on, retained=30, joint=10, recognised=12)

    def test_requires_every_stage(self):
        self.assertFalse(failures(self.on, self.off))
        for metric in ("spatial", "found", "active_joint", "retained", "recognised", "joint"):
            with self.subTest(metric=metric):
                self.assertTrue(failures({**self.on, metric: 0}, self.off))

    def test_detects_collapse_or_extra_predictions(self):
        self.assertIn("retention", failures(dict(self.on, across=20), self.off))
        self.assertIn("entry precision", failures(dict(self.on, false_alarms=110), self.off))
        self.assertIn("bursts", failures(dict(self.on, bursts=90), self.off))
        self.assertIn("pool control", failures(self.on, dict(self.off, joint=17)))

    def test_persistence_cannot_pass_without_entries(self):
        empty = dict(self.on, added=0, found=0, false_alarms=0, new_bursts=0)
        self.assertIn("entry recall", failures(empty, self.off))
        self.assertIn("entry precision", failures(empty, self.off))

    def test_missing_runs_are_not_a_pass(self):
        with self.assertRaises(ValueError):
            parse("bits columns")
