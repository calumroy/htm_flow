import unittest

from input_transfer import BITS, FAMILIES, encode, measure, stream


class InputTransferTests(unittest.TestCase):
    def test_continuous_binary_rows(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                groups = set()
                for stage, indices in stream(family, 47363):
                    groups.add(stage)
                    row = encode(indices)
                    self.assertEqual(len(row), BITS + 1)
                    self.assertEqual(set(row), set(b"01\n"))
                    self.assertEqual(row.count(b"1"), len(indices))
                self.assertIn("train", groups)
                self.assertGreater(len(groups), 1)

    def test_motion_offset_is_new(self):
        data = [(stage, encode(bits)) for stage, bits in stream("motion", 1)]
        trained = {row for stage, row in data if stage == "train"}
        self.assertTrue(all(row in trained for stage, row in data if stage == "clean"))
        unseen = [row for stage, row in data if stage == "unseen"]
        self.assertEqual(len(unseen), 24)
        self.assertTrue(trained.isdisjoint(unseen))

    def test_matched_histories_change_only_the_ending(self):
        merged = list(stream("merge", 47363))
        forked = list(stream("fork", 47363))
        self.assertEqual(len(merged), len(forked))
        decisions = 0
        for i, ((group, a), (other, b)) in enumerate(zip(merged, forked)):
            self.assertEqual(group, other)
            if i % 11 < 7:
                self.assertEqual(a, b)
            if group == "decision":
                self.assertEqual(i % 11, 7)
                decisions += a != b
        self.assertEqual(decisions, 60)

    def test_score_prior_forecast_across_stage_change(self):
        states = ["0,1,1,0 1,0,1,0 2,0,1,0",
                  "0,1,0,0 1,1,0,0 3,15,0,1", "3,15,0,1"]
        lines = (f"0 0 {step} 0 {layer} {row}"
                 for step, row in enumerate(states, 1) for layer in (1, 2))
        result = measure(["train", "before", "return"], lines)
        for layer in (1, 2):
            row = result["before", layer]
            self.assertEqual((row["added"], row["hits"], row["false"]), (2, 1, 1))
            self.assertEqual((row["bursts"], row["continued"]), (1, 0))
            self.assertEqual(result["return", layer]["continued"], 1)

    def test_truncated_trace(self):
        with self.assertRaises(ValueError):
            measure(["train"], iter(["0 0 1 0 1 0,1,0,0"]))


if __name__ == "__main__":
    unittest.main()
