"""R7425. Small exact decision trees without evaluation copy rates."""

import unittest
from fractions import Fraction as F

from rtm_repair_auditstop_check import _solve


class AuditStopCheck(unittest.TestCase):
    def test_informative_conflict_then_stop(self):
        worlds = [(F(1), F(1), F(1, 2)), (F(0), F(0), F(1, 2))]
        actions, schedules = _solve(worlds, 3, 2, F(1, 100))
        self.assertEqual(schedules, {0: (0, 0), 1: (1, 0), 2: (1, 0), 3: (1, 0)})
        self.assertEqual(actions[0, 0, 0, 0, 0], (0, 0, 0.5))
        self.assertEqual(actions[2, 0, 0, 0, 0], (1, 1, 0.5))
        self.assertEqual(actions[2, 1, 1, 0, 0], (0, 0, 1))
        self.assertEqual(actions[2, 1, 0, 0, 0], (0, 0, 0))
        expected = {
            (d, m, u, n, v)
            for d in range(4)
            for m in range(d + 1)
            for n in range(4 - d)
            if m + n <= 2
            for u in range(m + 1)
            for v in range(n + 1)
        }
        self.assertEqual(set(actions), expected)

    def test_ties_favor_stop_and_shorter_fixed_schedules(self):
        worlds = [(F(1), F(3, 4), F(3, 4)), (F(0), F(1, 4), F(1, 4))]
        # The gross gain from a single inspection is exactly its price.
        actions, schedules = _solve(worlds, 3, 1, F(1, 4))
        self.assertEqual(actions[1, 0, 0, 0, 0], (0, 0, 0.5))
        self.assertEqual(schedules[1], (0, 0))
        # A second equally reliable observation adds no expected accuracy.
        actions, schedules = _solve(worlds, 3, 2, F(0))
        self.assertEqual(actions[1, 0, 0, 0, 0], (1, 1, 0.5))
        self.assertEqual(actions[1, 1, 0, 0, 0], (0, 0, 0))
        self.assertEqual(schedules[1], (1, 0))

    def test_agreement_is_informative_only_after_conflict(self):
        # Neither type alone identifies the source. With one of each,
        # different answers identify history as the better source.
        worlds = [(F(h), F(c), F(h ^ c)) for h in range(2) for c in range(2)]
        actions, schedules = _solve(worlds, 3, 2, F(1, 20))
        self.assertEqual(actions[2, 0, 0, 0, 0], (1, 0, 0.5))
        self.assertEqual(actions[2, 1, 1, 0, 0], (2, 0, 0.5))
        self.assertEqual(actions[1, 1, 1, 0, 0], (2, 2, 0.5))
        self.assertEqual(actions[2, 1, 1, 1, 0], (0, 0, 1))
        self.assertEqual(actions[2, 1, 1, 1, 1], (0, 0, 0))
        self.assertEqual(schedules[2], (1, 1))
        self.assertEqual(schedules[3], (0, 0))

    def test_unrestricted_and_conflict_first_choices_differ(self):
        worlds = [(F(1), F(2, 3), F(4, 5)), (F(0), F(1, 3), F(1, 5))]
        actions, schedules = _solve(worlds, 2, 1, F(1, 100))
        self.assertEqual(actions[1, 0, 0, 0, 0], (2, 1, 0.5))
        self.assertEqual(schedules[1], (0, 1))
