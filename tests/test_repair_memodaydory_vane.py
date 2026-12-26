"""VANE checks against independent call accounting with off-grid histories."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_beacon as beacon
import rtm_repair_memodaydory_vane as v


class Vane(unittest.TestCase):
    def test_consistency(self):
        for d in (F(1, 3), F(7, 9)):
            for flip in (False, True):
                r = F(2, 3)
                z = v.exact(d, 2, r, flip)
                for cost, policy in ((0, "calibrated"), (F(1, 20), "priced")):
                    check = beacon.exact(d, 2, cost, r, flip)
                    for k in ("accuracy", "calls"):
                        self.assertEqual(z[policy][k], check["calibrated"][k])
                        if not cost:
                            self.assertEqual(z["reset"][k], check["ignore"][k])
                for name in ("conservative", "blind"):
                    self.assertLessEqual(z[name]["calls"], z["reset"]["calls"])

    def test_uninformative(self):
        for flip in (False, True):
            z = v.exact(F(1, 3), 2, F(1, 2), flip)
            self.assertEqual(z["conservative"], z["reset"])
            self.assertEqual(z["calibrated"], z["reset"])
            z = v.exact(F(1, 3), 3, 1, flip)
            self.assertEqual(z["conservative"], z["blind"])

    def test_reversal(self):
        for flip in (False, True):
            left = v.exact(F(7, 9), 5, F(1, 3), flip)
            right = v.exact(F(7, 9), 5, F(2, 3), flip)
            for arm in ("calibrated", "conservative", "priced", "reset"):
                self.assertEqual(left[arm], right[arm])

    def test_invalid(self):
        for r in (1.0, F(11, 10), -1):
            with self.assertRaises(ValueError):
                v.exact(F(1, 3), 3, r)
