import io
import unittest

from paired_transfer import labelled, origin, read


class PairedTransferTests(unittest.TestCase):
    def test_same_visits_in_both_controls(self):
        fork = list(labelled("fork", 7))
        self.assertEqual(fork, list(labelled("merge", 7)))
        self.assertEqual(sum(group == "decision" for group, _, _ in fork), 120)

    def test_attribution_requires_unanimous_evidence(self):
        records = {5: (1, 7), 6: (1, 7), 7: (1, 0)}
        self.assertEqual(origin([5, 6], records, 0, 7), "other_path")
        self.assertEqual(origin([5, 7], records, 0, 7), "other")
        self.assertEqual(origin([5, 8], records, 0, 7), "unknown")

    def test_learning_cells_are_distinct_from_output(self):
        trace = io.StringIO("0 0 1 0 1 0,15,0,1 1,0,1,0\n")
        details = io.StringIO("1 L2 A12 G12 S24,2\n")
        row = read((trace, details), 1, 1)
        self.assertEqual(row.learn, {2})
        self.assertEqual(row.active, {0, 1, 2, 3})
        self.assertEqual(row.segments, {24: {2}})

    def test_inconsistent_sources(self):
        raw = io.StringIO("0 0 1 0 2 0,1,1,0\n")
        with self.assertRaises(ValueError):
            read((raw, io.StringIO("1 L0 S0,3\n")), 2, 1)

    def test_random_endings_keep_the_cues(self):
        from paired_transfer import inputs
        fork, chance = (list(inputs(f, 7)) for f in ("fork", "chance"))
        self.assertEqual(list(labelled("chance", 7)), list(labelled("fork", 7)))
        changed = [i for i, (a, b) in enumerate(zip(fork, chance)) if a != b]
        self.assertTrue(changed)
        self.assertTrue(all(i % 11 >= 7 for i in changed))

    def test_compare_only_known_unambiguous_support(self):
        from collections import Counter
        from types import SimpleNamespace
        from paired_transfer import score_support
        high = SimpleNamespace(segments={0: {1}, 24: {2}, 48: {3}, 72: {4}, 73: {5}, 96: {6}})
        old = {0: {1, 2}, 24: {2}, 48: {2, 4, 5}, 72: {4}, 73: {5}}
        c = Counter()
        score_support(c, high, {1}, old)
        self.assertEqual(c, Counter(less_total=1, less_false=1, same_total=1,
                                    same_false=0, different_total=1, different_false=1))
