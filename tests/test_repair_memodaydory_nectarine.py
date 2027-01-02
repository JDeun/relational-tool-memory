import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_nectarine as n


class TestNectarine(unittest.TestCase):
    def test_boundary(self):
        w = tuple(range(1, 9))
        for p, k in [(0, "reset"), (F(1, 2), "soft"), (1, "trust")]:
            self.assertEqual(n.mixed(w, p), n.c.transfer(w, k))
        with self.assertRaises(ValueError):
            n.mixed(w, F(2))

    def test_skew(self):
        self.assertEqual(n.mixed((1,) + (0,) * 7, F(3, 4)), (25,) + (1,) * 7)
