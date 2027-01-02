import random
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from local_history import SegmentTrial, local_scores


def control(width, case, seed):
    """Simulate a segment that fires with all sources or with one missing."""
    rng = random.Random(seed)
    rules = {"direct": SegmentTrial(width, False), "verified": SegmentTrial(width),
             "exact": SegmentTrial(width, exact=True)}
    counts = Counter()
    for index in range(4096):
        missing = rng.randrange(2)
        mask = (1 << width) - 1 - missing
        decisions = {name: rule.flag(mask) for name, rule in rules.items()}
        random_hit = bool(rng.randrange(2))
        hit = {"common": True, "branch": not missing, "random": random_hit,
               "reversed": bool(missing) if index >= 2048 else not missing}[case]
        if index >= 256:
            counts["all", hit] += 1
            for name, flag in decisions.items():
                counts[name, hit] += int(flag)
        for rule in rules.values():
            rule.observe(mask, hit)
    return counts


class LocalHistoryTests(unittest.TestCase):
    def test_choose_then_verify_then_use(self):
        for exact in (False, True):
            rule = SegmentTrial(4, exact=exact)
            for step in range(16):
                self.assertFalse(rule.flag(14))
                rule.observe(15 if step % 2 else 14, bool(step % 2))
            self.assertTrue(rule.flag(14))
            self.assertFalse(rule.flag(15))
            rule.observe(14, True)
            self.assertFalse(rule.flag(14))

    def test_reversed_evidence_cannot_confirm_the_candidate(self):
        rule = SegmentTrial(4)
        for i in range(16):
            rule.observe(15 if i % 2 else 14, bool(i % 2) != (i >= 8))
        self.assertFalse(rule.accepted)
        self.assertIsNone(rule.candidate)

    def test_no_distinction_without_local_evidence(self):
        for exact in (True, False):
            rule = SegmentTrial(6, exact=exact)
            for i in range(120):
                rule.observe(63, bool(i % 2))
                self.assertFalse(rule.flag(63))

    def test_ignore_shared_credit_and_replaced_slots(self):
        rows = [(200, 1, 0, [(0, 0, 14 + i % 2)], bool(i % 2), None, 0)
                for i in range(16)]
        for sources, hit in [([(0, 0, 14)], False), ([(0, 0, 14), (1, 0, 14)], False),
                             ([(0, 0, 14)], None), ([(0, 1, 14)], False)]:
            rows.append((201, 1, 0, sources, hit, None, 0))
        with patch("local_history.observations", return_value=rows):
            t = local_scores(Path("unused"), (8, 8, 4, 3, 2, 0, 1))
        self.assertEqual(t["fork_error"], 3)
        self.assertEqual(t["fork_verified_error"], 1)
        self.assertEqual(t["fork_exact_error"], 1)

    def test_known_and_novel_continuations(self):
        for case in ("branch", "common"):
            scores = control(8, case, 85513)
            self.assertEqual(scores["verified", False], scores["all", False])
            self.assertEqual(scores["verified", True], 0)


if __name__ == "__main__":
    unittest.main()
