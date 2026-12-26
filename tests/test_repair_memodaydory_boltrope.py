"""Small hand cases for prefix overlap and probability-aware retention."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_boltrope as b


class Boltrope(unittest.TestCase):
    def test_skip_extremes(self):
        self.assertEqual(b.skip_bounds(3, 3), (0, 1))
        self.assertEqual(b.skip_bounds(3, 5), (2, 2))
        self.assertEqual(b.skip_bounds(3, 6), (3, 3))

    def test_revision_extremes(self):
        self.assertEqual(b.revision_bounds(4, 0, 3), (0, 0))
        self.assertEqual(b.revision_bounds(4, 2, 3), (1, 2))
        self.assertEqual(b.revision_bounds(4, 4, 3), (3, 3))
        with self.assertRaises(ArithmeticError):
            b.verify_range({0, 2}, (0, 2))

    def test_single_input(self):
        row = b.masks(1)
        self.assertEqual(row["jointMasks"], 12)
        self.assertEqual(row["revisionIntervals"], 8)
        self.assertEqual(row["skipWidthsByS"], [0, 0, 0])

    def test_one_corner(self):
        p = (F(1, 4), F(1, 2), F(1, 2), F(0))
        values, best = b.corner(p)
        self.assertEqual(values[()], F(0))
        self.assertEqual(values[(1, 2)], F(1, 12))
        self.assertEqual(values[(2, 3)], F(1, 3))
        self.assertEqual(best, F(1, 3))
        self.assertNotIn(b.ITEMS, values)
        self.assertEqual(b.benefit(b.ITEMS, p), -F(1, 12))


if __name__ == "__main__":
    unittest.main()
