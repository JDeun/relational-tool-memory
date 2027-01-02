import unittest
from fractions import Fraction as Q

import rtm_carry_online_budget_change_limit as a


class LimitTest(unittest.TestCase):
    def test_rational_upper_and_lower(self):
        system = {"a": [Q(-1, 2), Q(1), Q(-1)], "b": [Q(1), Q(-2), Q(0)]}
        lo, hi, _ = a.exact_bounds(system, [0.5], {"a": 2.0})
        self.assertEqual(lo, Q(-1, 4))
        self.assertEqual(hi, Q(-1, 4))
        self.assertEqual(a.decide(system)["decision"], "impossible")
        for weights in ({}, {"a": 0}, {"a": -1}, {"missing": 1}):
            with self.assertRaises(ValueError):
                a.exact_bounds(system, [0.5], weights)

    def test_two_incompatible_ends(self):
        system = {"a": [Q(-3, 4), Q(1), Q(0)], "b": [Q(1, 4), Q(-1), Q(0)]}
        for k in system:
            self.assertEqual(a.decide({k: system[k]})["decision"], "possible")
        lo, hi, _ = a.exact_bounds(system, [0.5], {"a": 2.0, "b": 2.0})
        self.assertEqual(hi, lo)
        self.assertEqual(hi, Q(-1, 4))
        self.assertEqual(a.decide(system)["decision"], "impossible")

    def test_ties_and_collapse(self):
        row = [0.25] + [0.5] * 72 + [0.125] * 72
        short = a.coefficients(row, 0.25, 24)
        full = a.coefficients(row, 0.25, 72)
        self.assertEqual(short[0], 0)
        self.assertEqual(short[1], 3 * full[1])
        self.assertEqual(short[-1], 3 * full[-1])
        self.assertEqual(a.decide({"tie": [Q(0)] * 3})["decision"], "open")
