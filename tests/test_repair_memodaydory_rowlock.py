"""ROWLOCK fixtures with small invented calibration cases only."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_rowlock as r


class Rowlock(unittest.TestCase):
    def test_factorization(self):
        self.assertEqual(r.check_independence(F(2, 5), F(1, 3)), F(1, 4))
        self.assertEqual(r.check_independence(F(2, 5), F(1)), 0)

    def test_ties(self):
        self.assertEqual(r.policy(F(1, 2), F(0), 0), "0")
        self.assertEqual(r.policy(F(17, 64), F(0), 1), "0")
        self.assertEqual(r.policy(F(47, 64), F(0), 1), "1")
        # For first signal 1 the recheck gain is exactly the conditional cost.
        self.assertEqual(r.policy(F(47, 98), F(0)), "0/1")

    def test_conditional_recheck(self):
        p = F(1, 5)
        self.assertEqual(r.policy(p, F(0)), "0/01")
        self.assertEqual(r.policy(p, F(1)), "0")
        self.assertEqual(r.score("0/01", p, F(0)), r.Value(F(69, 80), F(1), F(7, 20)))
        self.assertEqual(r.score("0/01", p, F(1)), r.Value(F(3, 4), F(1), F(7, 20)))

    def test_binomial_edges(self):
        self.assertEqual(r.binomial(3, F(1, 3)), ((8, 12, 6, 1), 27))
        self.assertEqual(r.binomial(2, F(0)), ((1, 0, 0), 1))
        self.assertEqual(r.binomial(2, F(1)), ((0, 0, 1), 1))

    def test_disagreement_fit(self):
        self.assertEqual(r.copy_estimate(4, 0), 1)
        self.assertEqual(r.copy_estimate(4, 1), F(1, 3))
        self.assertEqual(r.copy_estimate(4, 3), 0)

    def test_one_audit(self):
        rates = r.calibrated(1, F(2, 5), F(1, 3))
        self.assertEqual(rates["none"], r.Value(F(13, 25), F(0), F(0)))
        self.assertEqual(rates["firstOnly"], r.Value(F(3, 4), F(1), F(0)))
        # A single disagreement implies zero fitted copying; agreement implies full.
        self.assertEqual(rates["estimated"].second, rates["independent"].second / 4)
