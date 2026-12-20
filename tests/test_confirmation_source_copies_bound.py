import unittest
from fractions import Fraction as F

import rtm_carry_online_budget_confirmation_source_copies_bound as b


class TestSharedSource(unittest.TestCase):
    def test_normalization_and_bayes(self):
        for z in (0, 1):
            self.assertEqual(sum(b.joint(x, z) for x in b.SIGNALS), F(1, 2))
        for x in b.SIGNALS:
            p = b.joint(x, 1) / (b.joint(x, 1) + b.joint(x, 0))
            for k in b.COPIES:
                self.assertEqual(b.predict(x, k)[-1], p)
                self.assertEqual(b.predict(tuple(1 - v for v in x), k)[-1], 1 - p)

    def test_intervention(self):
        x = (0, 1, 0, 0)
        a, both = b.predict(x, 1), b.predict(x, 5)
        self.assertNotEqual(a[1], both[1])
        self.assertEqual(a[0], both[0])
        self.assertEqual(a[2:], both[2:])

    def test_old_risk(self):
        d, v = b.report()
        for row in v["scoresFraction"]:
            self.assertEqual(F(row[0, 0]), F(3, 16))
            self.assertEqual(F(row[0, 1]), F(3, 4))
            self.assertEqual(F(row[3, 2]), 0)
        self.assertFalse(d["suitableForSuperiority"])
