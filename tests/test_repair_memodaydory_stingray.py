import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_stingray as s


class Coupled(unittest.TestCase):
    def test_same(self):
        for mode in s.MODES:
            z = s.joint(Q(3, 8), Q(3, 8), True, mode)
            self.assertEqual(z[1, 0] + z[0, 1], 0)

    def test_intersection(self):
        a, b = Q(1, 4), Q(3, 8)
        for m, target in zip(s.MODES, (a, Q(3, 32), Q()), strict=True):
            z = s.joint(a, b, False, m)
            self.assertEqual(z[1, 1], target)
            self.assertEqual(z, s.grid(a, b, False, m))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            s.joint(Q(1, 2), Q(1, 3), True, "common")
        with self.assertRaises(ValueError):
            s.iid(2, Q(3, 4), Q(1, 2))

    def test_two_signs(self):
        z = s.iid(2, Q(1, 2), Q(1, 2))
        self.assertEqual(z["tie"], Q(1, 2))
        self.assertEqual(z["reverse"], Q(1, 4))

    def test_single_event(self):
        z = s.iid(1, Q(1, 4), Q(1, 8))
        self.assertEqual(z["tie"], Q(5, 8))
        self.assertEqual(z["reverse_or_tie"], Q(3, 4))

    def test_degenerate(self):
        self.assertEqual(s.iid(3, Q(), Q())["tie"], 1)
        self.assertEqual(s.iid(3, Q(1), Q())["positive"], 1)
        self.assertEqual(s.iid(3, Q(), Q(1))["reverse"], 1)
