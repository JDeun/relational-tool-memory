"""Independent checks of the cue with non-study parameters."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_beacon as a
import rtm_repair_memodaydory_buoy as b

D = F(1, 3)
C = F(1, 13)


class Beacon(unittest.TestCase):
    def test_equivalence(self):
        for rev in (False, True):
            ref = b.exact(D, 2, C, rev)
            self.assertEqual(a.exact(D, 2, C, F(1, 2), rev)["calibrated"], ref["reset"])
            self.assertEqual(a.exact(D, 2, C, F(2, 3), rev)["ignore"], ref["reset"])
            target = a.exact(D, 2, C, F(int(not rev)), rev)
            if not rev:
                self.assertEqual(target["calibrated"], ref["adaptive"])
            self.assertEqual(target["blind"], ref["adaptive"])
            self.assertEqual(
                a.exact(D, 2, C, 1, rev)["calibrated"],
                a.exact(D, 2, C, 0, rev)["calibrated"],
            )

    def test_average_optimality(self):
        prior = None
        for r in (F(1, 2), F(2, 3), F(3, 4), F(4, 5), F(1)):
            values = [a.exact(D, 2, C, r, k) for k in (False, True)]
            utility = {p: sum(v[p]["utility"] for v in values) / 2 for p in a.POLICIES}
            self.assertEqual(max(utility.values()), utility["calibrated"])
            if prior is not None:
                self.assertGreaterEqual(utility["calibrated"], prior)
            prior = utility["calibrated"]

    def test_no_history(self):
        for rev in (False, True):
            values = a.exact(D, 0, C, F(2, 3), rev)
            self.assertEqual(values["calibrated"], values["ignore"])
            self.assertEqual(values["blind"], values["ignore"])

    def test_raw_interpolation(self):
        r = F(2, 3)
        for rev in (False, True):
            left, right = [a.exact(D, 2, C, i, rev)["blind"] for i in (0, 1)]
            middle = a.exact(D, 2, C, r, rev)["blind"]
            for key in middle:
                self.assertEqual(middle[key], (1 - r) * left[key] + r * right[key])
        with self.assertRaises(ValueError):
            a.exact(D, 2, C, F(3, 2))
