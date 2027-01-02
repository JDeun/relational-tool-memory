import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_xenon as x


class Xenon(unittest.TestCase):
    def test_cross(self):
        self.assertEqual(x.crossing(Q(-3), Q(1)), "3/4")

    def test_flat(self):
        self.assertEqual(x.crossing(0, 0), "all")
        self.assertIsNone(x.crossing(2, 2))

    def test_outside(self):
        self.assertIsNone(x.crossing(Q(5), Q(2)))

    def test_affine(self):
        panel = {
            (e, d): {"value": {"table": {"net": e * d + 2 * e - 3 * d}}}
            for e in x.ERRORS
            for d in x.SHIFTS
        }
        self.assertTrue(x.check(panel))
        panel[Q(1, 2), Q(1, 4)]["value"]["table"]["net"] += 1
        with self.assertRaises(ArithmeticError):
            x.check(panel)
