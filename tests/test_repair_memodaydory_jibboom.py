import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_jibboom as j


class JibboomTest(unittest.TestCase):
    def test_cross(self):
        self.assertEqual(j.boundary(2, -1), Q(2, 3))
        self.assertEqual(j.mixture(2, -1, Q(2, 3)), 0)
        with self.assertRaises(ArithmeticError):
            j.boundary(2, 0)

    def test_tie(self):
        rows = [
            (None, Q(1, 2), Q(1, 2), Q(1, 4), -Q(1, 4)),
            (None, Q(1, 2), Q(1, 2), Q(1, 8), -Q(1, 4)),
        ]
        self.assertEqual(j.evaluate(rows, Q(1, 2))["stop"], 1)
        self.assertEqual(j.evaluate(rows, Q(1, 3))["stop"], Q(1, 2))
        self.assertGreater(j.evaluate(rows, Q(2, 5))["gain"], 0)
