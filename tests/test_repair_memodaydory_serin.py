"""Small analytic cases for SERIN."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_serin as s


class SerinTests(unittest.TestCase):
    def test_recover_non_coordinate_axis(self):
        u, v = (F(3, 5), F(4, 5)), (F(1), F(0))
        self.assertEqual(s.recover(s.matrix(u, v), u), v)

    def test_oblique_cross_term(self):
        x = ((0, 0), (0, 0))
        case = s.internal(x, 1, 1, (1, 1))
        self.assertEqual(case["cross"], F(-81, 20))
        self.assertEqual(case["penalty"], F(-81, 16))
        self.assertEqual(case["full"], s.gaussian(x, s.means(1, 1, (1, 1))))

    def test_absent_relation(self):
        x = ((1, 2), (-1, 0))
        case = s.internal(x, 1, 0, (1, -1))
        self.assertEqual(case["full"], F(15, 4))
        self.assertEqual(case["full"], case["without_cross"])

    def test_ties_excluded(self):
        row = {"full": 1, "without_cross": 2}
        self.assertFalse(s.reversal(row, {"full": 1, "without_cross": 0}))
        self.assertTrue(s.reversal(row, {"full": 2, "without_cross": 1}))
