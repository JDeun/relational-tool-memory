import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_basslet as f


class Basslet(unittest.TestCase):
    def test_dependent_rows(self):
        rows = [(6, 3, 0), (2, 1, 0), (0, 3, 6), (2, 4, 6)]
        self.assertEqual(len(f.extend({}, rows)), 2)

    def test_base_immutable(self):
        base = f.extend({}, [(0, -6, 4)])
        added = f.extend(base, [(0, 3, -2), (2, 0, 1)])
        self.assertEqual(base, {1: (0, 3, -2)})
        self.assertEqual(len(added), 2)

    def test_zero_row(self):
        self.assertEqual(f.extend({}, [(0, 0)]), {})

    def test_rational_response(self):
        rows = ((2, 1), (1, 2))
        self.assertEqual(f.observed(rows, 3, (Q(1, 4), Q(3, 4))), (Q(5, 12), Q(7, 12)))

    def test_separate_channels(self):
        self.assertEqual(f.multiply((3, 5, 7), (1, -1, 2)), (3, -5, 14))
