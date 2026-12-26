"""Small hand examples for the before/after decision objective."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_deadeye as d


class Deadeye(unittest.TestCase):
    def test_common_source(self):
        self.assertEqual(d.masses(6), (10, 6, 0, 0))
        self.assertEqual(d.stats((0, 1), 6), (16, 6, 6, 16, 6, 10))
        with self.assertRaises(ValueError):
            d.masses(7)

    def test_decisions(self):
        self.assertEqual(d.ACTIONS[d.choose((0, 1, 0), False)], (0, 1))
        self.assertEqual(d.ACTIONS[d.choose((0, 1, 0), True)], (0, 0))
        self.assertEqual(d.ACTIONS[d.choose((1, 1, 0), False)], (0, 1))
        with self.assertRaises(ValueError):
            d.choose((0, 0, 0), False)

    def test_one_event(self):
        for pair in (False, True):
            full, coarse = d.policy(1, pair)
            self.assertTrue(all(sum(row) == 16 for row in full + coarse))
            assembled = [[0] * 4 for _ in d.WORLDS]
            for weights in [(5, 7, 9), (1, 3, 5), (5, 3, 1), (5, 3, 1)]:
                for i, w in enumerate(weights):
                    assembled[i][d.choose(weights, pair)] += w
            self.assertEqual(assembled, full)

    def test_fixed_prediction(self):
        result = d.expected(d.constant([1, 1, 1]), 0)
        self.assertEqual(result[2], F(3, 16))
        self.assertEqual(result[3], 1)
        self.assertEqual(result[4] + result[5], 1)
        with self.assertRaises(ArithmeticError):
            d.expected(d.constant([1, 1, 1]), 1)
