"""Hand checks for JIB. No registered panel."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_jib as j


class FiniteCalibration(unittest.TestCase):
    def test_noise(self):
        self.assertEqual(j.disagreement(Q(1, 2)), Q(399, 2048))
        self.assertEqual(j.disagreement(1), 0)
        self.assertEqual(j.binomial(2, Q(1, 2)), (Q(1, 4), Q(1, 2), Q(1, 4)))
        self.assertEqual(j.survival(j.binomial(2, Q(0))), [1, 0, 0, 0])

    def test_inclusive_tail_strict_boundary(self):
        tails = {Q(1, 4): [1, Q(1, 10), 0], Q(3, 4): [1, Q(1, 20), 0]}
        self.assertEqual(j.upper(tails, 1), Q(1, 4))
        self.assertEqual(j.upper(tails, 2), 0)

    def test_rounding(self):
        self.assertEqual(j.point(1, 0), 1)
        self.assertEqual(j.point(1, 1), 0)
        # The raw estimate is exactly 5/8, midway between 1/2 and 3/4.
        self.assertEqual(j.point(8192, 1197), Q(3, 4))
        with self.assertRaises(ValueError):
            j.point(2, 3)

    def test_budget_event_is_not_mean(self):
        good = dict.fromkeys(j.METRICS, Q(0))
        good.update(initial=Q(0), withinBudget=True)
        bad = {**good, "withinBudget": False, "changeOther": Q(1, 10)}
        row = j.average({0: Q(1, 2), 1: Q(1, 2)}, 1, {0: bad, 1: good})
        self.assertTrue(row["meanWithinBudget"])
        self.assertEqual(row["breach"], Q(1, 2))

    def test_copy_fit_keeps_fallback(self):
        self.assertEqual(j.choose(Q(1)), j.FIXED)
        self.assertEqual(j.FIXED[3, 1], Q(328, 425))
