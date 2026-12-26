import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_bluegannet as g


class Bound(unittest.TestCase):
    def test_half_open(self):
        self.assertEqual(g.draw((1, 1, 2), Q(1, 4)), 1)
        self.assertEqual(g.draw((1, 1, 2), Q(0)), 0)
        self.assertEqual(g.draw((1, 1, 2), Q(1, 2)), 2)

    def test_two_distinct_corners(self):
        # Maximum before = 2/(2+1+1/2). Minimum through = (1/2+1)/(1/2+1+2).
        box = g.box((1, 1, 1), (1, 0, 1), 2)
        self.assertEqual(g.cuts(box, 1), (Q(4, 7), Q(3, 7)))
        self.assertGreater(g.check((1, 1, 1), (1, 0, 1), Q(1, 2), 2), 0)

    def test_equality_at_prefix(self):
        # At 3/2, the upper mass of token zero is 3/4. Token one still wins.
        self.assertEqual(g.max_safe((2, 1), (1, 0), Q(3, 4)), g.GRID // 2)

    def test_equality_through_selection(self):
        # At 3/2, the lower mass of token zero reaches 2/3. Token zero loses.
        self.assertEqual(g.max_safe((3, 1), (1, 0), Q(2, 3)), g.GRID // 2 - 1)

    def test_grid_endpoints(self):
        self.assertEqual(g.max_safe((1, 1), (1, 1), Q(1, 2)), 0)
        self.assertEqual(g.max_safe((1, 1), (0, 0), Q(1, 2)), g.GRID)

    def test_invalid_parameters(self):
        for x in (1, -1):
            with self.assertRaises(ValueError):
                g.draw((1, 1), x)
        with self.assertRaises(ValueError):
            g.max_safe((1, 1), (1,), Q(1, 2))
