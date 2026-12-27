"""Hand checks on a different rank-one matrix and nonorthogonal direction."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_firefinch as f


class TestFirefinch(unittest.TestCase):
    def test_rational_root(self):
        self.assertEqual(f.root(Q(49, 81)), Q(7, 9))

    def test_positive_pivot(self):
        p = ((Q(9), -Q(12)), (-Q(12), Q(16)))
        self.assertEqual(f.main_axis(p), (Q(5), (-Q(3, 5), Q(4, 5))))

    def test_inverse(self):
        # u=(0,1), z=(3,2), M=u z^T + z u^T.
        matrix = ((Q(0), Q(3)), (Q(3), Q(4)))
        self.assertEqual(f.invert(matrix, (Q(0), Q(1))), (Q(3), Q(2)))
