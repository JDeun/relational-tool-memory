"""Synthetic controls for the known-world two-read oracle."""

import unittest
from fractions import Fraction as F

from rtm_repair_memodaydory_keydp import optimal


class KnownWorldDP(unittest.TestCase):
    def test_weak_observations_and_informative_first_reads(self):
        # Even two contrary replies cannot overcome prior odds of 31 to 1.
        self.assertEqual(optimal(F(1, 32), F(12, 32)), F(31))
        # In the opposite regime an unused site is preferable to a repeat.
        self.assertEqual(optimal(F(12, 32), F(1, 32)), 24 * F(20, 32) + 8 * F(31, 32))

    def test_repeat_opportunity_and_adaptive_choice(self):
        # A single observation never changes the MAP answer. Two consecutive
        # contradictions yield a gain of (9 - 7) / 128 over keeping the old one.
        q, e = F(1, 8), F(1, 4)
        self.assertEqual(optimal(q, e, 1, 1), F(7, 8))
        self.assertEqual(optimal(q, e, 2, 1), F(7, 8) + F(1, 64))
        # If the first reply agrees (11/16), use the last two calls elsewhere.
        adaptive = F(7, 4) + (1 + F(11, 16)) * F(1, 64)
        self.assertEqual(optimal(q, e, 3, 2), adaptive)
        self.assertEqual(optimal(1 - q, 1 - e, 3, 2), adaptive)

    def test_perfect_uninformative_and_certain_cases(self):
        q = F(3, 8)
        for budget in (0, 1, 8, 16, 32):
            with self.subTest(budget=budget):
                for e in (0, 1):
                    result = optimal(q, e, budget, 16)
                    self.assertIsInstance(result, F)
                    self.assertEqual(result, 16 * (1 - q) + min(budget, 16) * q)
                self.assertEqual(optimal(q, F(1, 2), budget, 16), F(10))
        self.assertEqual(optimal(0, 0), F(32))
        self.assertEqual(optimal(1, 0), F(32))

    def test_invalid_inputs(self):
        for args in ((-1, 0), (1, 2), (0, 0, -1), (0, 0, 33), (0, 0, 7, 3)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                optimal(*args)
