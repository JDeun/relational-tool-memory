import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_rhodium as r


class Rhodium(unittest.TestCase):
    def test_weights(self):
        self.assertEqual(
            r.scaled([[Q(1, 2), Q(1, 3)], [Q(1, 6), Q(0)]]), [[3, 2], [1, 0]]
        )

    def test_tie(self):
        signs, values = r.answers([0, -0.5, 1, 1], [-0.8, 0.2, -0.7, 0])
        self.assertEqual(signs, (1, -1, 1, 1))
        self.assertEqual(values, (0.8, -0.2, 0.7, 0))

    def test_omit(self):
        y = (1, 1, 1, 1)
        alt = (-1, -1, 1, 1)
        a = r.score([[3, 1]], [y, alt], [y], [y])
        self.assertEqual(a["hit"], 0.875)
        self.assertEqual(a["joint"], 0.75)
        self.assertEqual(a["worst"], 0)
        self.assertEqual(a["qhit"], [0.75, 0.75, 1, 1])
        self.assertEqual(a["omit"][0], a["worlds"][1])
        self.assertEqual(a["mse"], 0.5)

    def test_inconsistent(self):
        y = (1, 1, 1, 1)
        alt = (-1, -1, 1, 1)
        bad = (1, 1, -1, 1)
        a = r.score([[1, 1]], [y, alt], [bad], [bad])
        self.assertEqual(a["invalid"], 1)
        self.assertEqual(a["joint"], 0)

    def test_confidence(self):
        y = (1, 1, 1, 1)
        a = r.score([[1, 1]], [y, y], [y], [(-0.5,) * 4])
        self.assertEqual(a["mse"], 0)
        self.assertEqual(a["adjusted_mse"], 0.25)
