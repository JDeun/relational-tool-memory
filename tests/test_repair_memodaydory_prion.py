"""Hand-check two sign couplings and a normal-tail reference point."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_prion as p


class PrionTests(unittest.TestCase):
    def test_reversed_relation(self):
        a, y = p.world(1, (1, -1), 1, -1, -1)
        b, z = p.world(-1, (-1, 1), 1, -1, -1)
        self.assertEqual(a, b)
        self.assertEqual(a[1][0], (F(3, 4), 1, F(7, 4)))
        self.assertEqual((y, z), (1, -1))

    def test_missing_relation(self):
        a, y = p.world(1, (-1, 1), -1, 0, 1)
        b, z = p.world(-1, (1, -1), -1, 0, 1)
        self.assertEqual(a, b)
        self.assertEqual(a[2][0], 0)
        self.assertEqual((y, z), (1, -1))

    def test_normal_tail(self):
        self.assertEqual(p.orientation_error(0), 0.5)
        self.assertAlmostEqual(p.orientation_error(1), 0.10564977366685535)
