"""Small analytical checks for adapting with a stale calibration."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_spurfowl as s


class TestSpurfowl(unittest.TestCase):
    def test_redraw_keeps_coincidences(self):
        # All three old responses agree, so all old permutations are equiprobable.
        kept, redrawn = s.branches((1, 1, 1), (1, -1, 1))
        self.assertEqual(kept, redrawn)
        self.assertEqual(kept[0], 6 * (25 * 7 * 16) * (25 * 25 * 16))
        self.assertEqual(s.mixture((1, 2), (5, 6), Q(1, 4)), (8, 12))

    def test_no_information_stops_positive(self):
        weights = (1,) * len(s.STATES)
        plan, score = s.optimize(weights, 1)
        self.assertIsNone(plan.kind)
        self.assertEqual(plan.answer, 1)
        self.assertEqual(s.report(score, 12 * 32)["net"], Q(1, 2))

    def test_tied_types_and_wrong_assumption(self):
        # Either of two opposite orders reveals the target. Type zero wins the tie.
        def pair(direction):
            return tuple(int(z[0] == direction * r and z[2] == 0) for r, z in s.STATES)

        plan, score = s.optimize(pair(1), 1)
        self.assertEqual(plan.kind, 0)
        self.assertEqual(s.report(score, 64)["net"], Q(25, 32) - Q(1, 64))
        actual = s.report(s.score(plan, pair(-1), 1), 64)
        self.assertEqual(actual["hits"], Q(7, 32))
        self.assertEqual(actual["tests"], 1)
