"""Hand checks for the signed simplex and duplicated intercept control."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_shackle as s


class Shackle(unittest.TestCase):
    def test_simplex(self):
        rows = list(s.grid())
        self.assertEqual(len(set(rows)), 35)
        self.assertTrue(all(sum(p) == 8 and min(p) > 0 for p in rows))
        self.assertEqual(
            s.memory((2, 1, 1, 4), s.TABLES["xor"])[-4:],
            (F(-1, 4), F(1, 8), F(1, 8), F(-1, 2)),
        )

    def test_orthogonal(self):
        a = s.memory((0, 8, 0, 0), s.TABLES["or"])
        b = s.memory((8, 0, 0, 0), s.TABLES["or"])
        x, y = s.contrasts(a, b)
        self.assertEqual(s.dot((1, *a), x), F(20, 21))
        self.assertEqual(s.dot((1, *a), y), F(40, 41))
        self.assertEqual(s.dot((1, *b), y), F(-40, 41))

    def test_intercept_not_duplicated(self):
        a = (F(1),)
        b = (F(0),)
        x, y = s.contrasts(a, b)
        self.assertNotEqual(x[0], 0)
        with self.assertRaises(ArithmeticError):
            s.stationary(y, a, b, s.PENALTY)
