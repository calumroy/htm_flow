import unittest
from collections import Counter, deque

from cell_routes import Cell, Replay, compare


class CellRouteTests(unittest.TestCase):
    def test_repeated_opposite_outcomes_are_required(self):
        cell = Cell(3)
        a, b = ((0, 0),), ((1, 0),)
        for n in range(4):
            self.assertEqual(cell.inspect(b), (False, n >= 2, False))
            cell.resolve(a, True)
            cell.resolve(b, False)
        self.assertEqual(cell.inspect(b), (False, True, True))
        cell.resolve(b, True)
        self.assertEqual(cell.inspect(b), (False, False, False))
        self.assertTrue(cell.inspect(a)[0])

    def test_one_joint_confirmation_per_cell(self):
        model = Replay(False)
        model.advance(set(), set(), {0: 7, 1: 11}, set())
        outcomes, entries = model.advance({0}, set(), {0: 7}, set())
        self.assertEqual(outcomes, [(True, False, False)])
        joint = ((0, 0), (1, 0))
        self.assertEqual(entries[0][0], joint)
        outcomes, entries = model.advance({0}, set(), {}, set())
        self.assertFalse(outcomes or entries)
        self.assertIn(0, model.held)
        self.assertEqual(model.cells[0].records, {joint: 1})
        model.advance(set(), set(), {1: 7}, set())
        self.assertFalse(model.held)
        model.advance({0, 1, 2, 3}, {0}, {}, set())
        self.assertFalse(model.held)
        self.assertEqual(model.cells[0].records, {joint: 1})

    def test_old_forecast_resolves_before_slot_reuse(self):
        model = Replay(True)
        model.advance(set(), set(), {0: 7}, {0})
        outcomes, entries = model.advance({0}, set(), {}, set())
        self.assertEqual(outcomes, [(True, False, False)])
        self.assertEqual(entries[0][1], (0,))
        self.assertFalse(model.cells[0].records or model.held)
        model.advance(set(), set(), {0: 7}, set())
        _, entries = model.advance({0}, set(), {}, set())
        self.assertEqual(entries[0][1], (1,))
        self.assertFalse(entries[0][2])

    def test_only_local_slots_change_a_decision(self):
        for extra in ({}, {6: 7, 12: 7}):
            model = Replay(True)
            for _ in range(4):
                model.advance(set(), set(), {0: 7, **extra}, set())
                model.advance({0}, set(), {}, set())
                model.advance(set(), set(), {1: 7, **extra}, set())
                model.advance(set(), set(), {}, set())
            model.advance(set(), set(), {1: 7, **extra}, set())
            self.assertEqual(model.pending[0][1], (False, True, True))

    def test_slot_capacity_and_growth(self):
        cell = Cell(2)
        for slot in range(3):
            cell.resolve(((slot, 7),), True)
        self.assertEqual(len(cell.records), 2)
        self.assertNotIn(((0, 7),), cell.records)
        cell.retire(1)
        self.assertEqual(list(cell.records), [((2, 7),)])

    def test_return_requires_same_version_and_prior_confirmation(self):
        for known, version, expected in [(True, 0, 1), (False, 0, 0), (True, 1, 0)]:
            totals, history = Counter(), deque(maxlen=2)
            for label, slot, v in [(0, 2, 0), (1, 1, 0), (0, 2, version)]:
                entry = {0: (((slot, 0),), (v,), known)}
                compare(history, label, {0}, entry, totals, "last")
            self.assertEqual(totals["last_same_active"], 1)
            self.assertEqual(totals["last_same_restored"], expected)
