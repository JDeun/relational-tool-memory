"""Small arithmetic checks for repeat linkage and matrix inversion."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_bluebill as b


class TestBluebill(unittest.TestCase):
    def test_redraw_coincidence(self):
        pair = (1, -1)
        cases = list(b.second_signs(pair, Q(1, 2)))
        self.assertEqual(sum(p for x, p in cases if x == pair), Q(5, 8))
        self.assertEqual(sum(p * x[0] for x, p in cases), Q(1, 2))

    def test_projected(self):
        matrix = ((Q(12), Q(-8)), (Q(-8), Q(0)))
        self.assertEqual(b.projected(matrix, b.U), (3, -4))

    def test_rational_root(self):
        self.assertEqual(b.exact_root(Q(25, 49)), Q(5, 7))
        with self.assertRaises(ValueError):
            b.exact_root(Q(3, 4))

    def test_one_mean(self):
        self.assertEqual(b.mean(1, (1, -1), -1, 1), (Q(-3, 25), Q(-24, 25)))
