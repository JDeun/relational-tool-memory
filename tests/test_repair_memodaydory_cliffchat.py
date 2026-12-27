"""Hand checks of calibration marginals, least norm and infeasibility."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_cliffchat as c


class TestCliffchat(unittest.TestCase):
    def test_mixed_channel(self):
        self.assertEqual(c.law(1, Q(1, 3)), (Q(5, 8), Q(1, 8), Q(1, 8), Q(1, 8)))
        self.assertEqual(c.law(0, Q(1)), (Q(1, 2), Q(0), Q(0), Q(1, 2)))

    def test_pivot(self):
        self.assertEqual(c.solve(((0, 2), (1, 1)), (1, 2)), (Q(3, 2), Q(1, 2)))

    def test_smallest_variance(self):
        rows = ((Q(1), Q(0), Q(0)), (Q(0), Q(1, 4), Q(3, 4)))
        weights, dual = c.weighted_solution(rows, (Q(1, 2), Q(1, 2)), (Q(0), Q(1)))
        self.assertEqual(weights, (Q(0), Q(1), Q(1)))
        self.assertEqual(dual, (Q(0), Q(1, 2)))

    def test_perfect_copy(self):
        arbitrary = (1, 11, -23, 7)
        values = [c.dot(c.law(k, Q(1)), arbitrary) for k in c.STATES]
        self.assertEqual(values[2], (values[0] + values[1]) / 2)
