"""Small binomial identities for THORNBILL."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_thornbill as t


class Hand(unittest.TestCase):
    def test_one(self):
        p, m = Q(1, 3), Q(1, 2)
        first, var = t.moments(1, p, m)
        self.assertAlmostEqual(first, 1 / 18)
        self.assertAlmostEqual(var, 1 / 27 - 1 / 324)

    def test_discrete(self):
        for p in (Q(1, 8), Q(5, 6)):
            m = Q(-3, 4)
            for x, y in zip(t.exact(6, p, m), t.moments(6, p, m), strict=True):
                self.assertAlmostEqual(float(x), y)
        with self.assertRaises(ValueError):
            t.weights(3, 1)

    def test_pool(self):
        a = t.law(False)
        b = t.law(True)
        self.assertEqual(t.pool(a), (Q(21, 32), Q(10, 21)))
        for (mode, j), p in a.items():
            self.assertEqual(p, b[1 - mode, j])
        self.assertAlmostEqual(
            t.risk(5, True, True)["risk"], t.risk(5, False, True)["risk"]
        )
        self.assertEqual(t.risk(5, False, toward=1)["variance"], 0)
