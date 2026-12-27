"""Short non-study calculations for BROADBILL."""

import unittest
from fractions import Fraction as F
from math import comb

import rtm_repair_memodaydory_broadbill as b


class Hand(unittest.TestCase):
    def test_moments(self):
        self.assertEqual(b.moments(0, 0), (F(9, 32),) * 3)
        self.assertEqual(b.moments(1, 0), b.moments(1, 1))
        self.assertEqual(b.moments(3, 0), b.moments(3, 3))
        same, fresh, inv = b.moments(3, 0)
        self.assertGreater(same, fresh)
        self.assertGreater(fresh, inv)

    def test_compress(self):
        self.assertEqual(b.shrink(F(1, 4), 1, 1), F(-1, 4))
        self.assertEqual(b.shrink(F(1, 4), 2, 0), F(2, 5))
        self.assertEqual(b.shrink(F(1, 4), 2, 1), 0)
        self.assertEqual(b.shrink(F(1, 4), 2, 2), F(-2, 5))
        with self.assertRaises(ValueError):
            b.shrink(F(1, 4), 3, 1)
        self.assertEqual(len(b.rules(3, 0, 2, 0)[1]), 15)

    def test_transition(self):
        for i in range(5):
            self.assertEqual(
                [
                    sum(c)
                    for c in zip(*(b.transitions(i, j) for j in range(5)), strict=True)
                ],
                [5] * 3,
            )
        for r in range(3):
            total = sum(
                comb(2, k) * sum(b.full(2, k, 1, j)[r])
                for k in range(3)
                for j in range(2)
            )
            self.assertEqual(total, 100 * 16**4)

    def test_threshold(self):
        self.assertEqual(b.threshold(3, -1), F(1, 4))
        self.assertIsNone(b.threshold(0, -1))
        self.assertEqual(b.threshold(2, 0), 0)
