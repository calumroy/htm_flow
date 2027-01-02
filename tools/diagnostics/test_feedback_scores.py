import tempfile
import unittest
from pathlib import Path

from feedback_scores import available, closest, columns, frame, repeated, score


class FeedbackTests(unittest.TestCase):
    def test_persistence_requires_identical_cells_and_no_bursts(self):
        one = frame(0, ["1,1,0,0"])
        other = frame(1, ["1,2,0,0"])
        burst = frame(2, ["1,15,0,1"])
        self.assertEqual(repeated([one, one]), {(1, 0)})
        self.assertFalse(repeated([one, other, burst, one]))
        self.assertEqual(columns({(1, 0), (1, 1)}), 1)
        self.assertEqual(len(burst.active), 4)
        self.assertFalse(burst.stable)

    def test_feedback_available_when_forecast_is_made(self):
        rows = {(1, 0, 1): frame(0, ["1,1,0,0", "2,15,0,1"]),
                (1, 0, 2): frame(1, ["1,1,0,0", "2,1,0,0", "3,2,0,0"]),
                (1, 0, 3): frame(2, ["3,2,0,0"])}
        raw, held = available(rows, 1, 0, 4)
        self.assertEqual(raw, {(1, 0), (2, 0), (3, 1)})
        self.assertEqual(held, {(1, 0)})

    def test_empty_or_tied_reference_abstains(self):
        refs = {1: {4}, 2: {5}}
        for query in [set(), {4, 5}, {7}]:
            self.assertIsNone(closest(query, refs))

    def test_score_uses_last_shared_input_and_frozen_references(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run"
            with path.open("w") as stream:
                for epoch in range(141, 221):
                    for label in range(2):
                        for pos in range(4):
                            token = pos if pos in (1, 2) else label*4 + pos
                            col = label + 2 if pos == 3 else label
                            # Swap the observed endings during scoring only.
                            if epoch > 200 and pos == 3:
                                col ^= 1
                            for layer in (1, 2):
                                pred = f" {label+2},0,1,0" if pos == 2 else ""
                                print(epoch, label, pos, token, layer,
                                      f"{col},1,0,0{pred}", file=stream)
            result = list(score(path))[-1]
            self.assertEqual(result["prefix_correct"], 40)
            self.assertEqual(result["state_correct"], 40)
            self.assertEqual(result["raw_correct"], 40)
            self.assertEqual(result["held_correct"], 40)
            self.assertEqual(result["held_abstain"], 0)
            self.assertEqual(result["ending_correct"], 40)
            self.assertEqual(result["joint"], 0)
            self.assertEqual(result["actual_correct"], 0)
            self.assertEqual(result["fork_hits"], 0)
            self.assertEqual(result["fork_false"], 40)
            self.assertEqual(result["paired_entries"], 40)
            self.assertEqual(result["covers_both"], 0)
            self.assertEqual(result["same_forecast"], 0)
            self.assertEqual(result["steps"], 120)
            self.assertEqual(result["retained"], 80)
            # Forecast both endings every time. Recall alone looks perfect.
            path.write_text(path.read_text().replace("3,0,1,0", "2,0,1,0")
                            .replace("2,0,1,0", "2,0,1,0 3,0,1,0"))
            both = list(score(path))[-1]
            self.assertEqual(both["fork_recall"], 100)
            self.assertEqual(both["fork_precision"], 50)
            self.assertEqual(both["covers_both"], 40)
            self.assertEqual(both["same_forecast"], 40)
            with path.open("a") as stream:
                print("220 1 3 7 2 1,1,0,0", file=stream)
            with self.assertRaises(ValueError):
                list(score(path))
