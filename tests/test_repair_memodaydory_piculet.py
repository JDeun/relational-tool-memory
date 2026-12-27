"""Small Gaussian fourth-moment checks."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_piculet as p


class TestPiculet(unittest.TestCase):
    def test_scalar_fourth(self):
        # E[(2 + g)^4] at variance 3.
        self.assertEqual(p.fourth((2,), ((3,),), (0, 0, 0, 0)), 16 + 6 * 4 * 3 + 27)

    def test_correlated_wick(self):
        self.assertEqual(p.fourth((0, 0), ((2, -1), (-1, 3)), (0, 0, 1, 1)), 8)

    def test_rank_one_noise(self):
        self.assertEqual(
            p.covariance((Q(0), Q(0)), (Q(2), -Q(1, 2))), ((4, -1), (-1, Q(1, 4)))
        )
