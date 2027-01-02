"""Hand checks of one-record probabilities, classes and rational rounding."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_tityra as t


class TestTityra(unittest.TestCase):
    def test_forced_vs_passive(self):
        x = (1, -1, 1)
        u = (1, -1, 0)
        self.assertEqual(t.likelihood(x, u, Q(1, 2), 1), Q(9, 32))
        self.assertEqual(t.likelihood(x, u, Q(1, 2), -1), Q(1, 32))
        self.assertEqual(t.likelihood(x, u, Q(0), 1), Q(1, 8))

    def test_categories(self):
        self.assertEqual(t.group((1, 1, -1, -1, -1, 1)), "match")
        self.assertEqual(t.group((1, 1, -1, 1, -1, -1)), "different")
        self.assertEqual(t.group((-1, -1, -1, 1, -1, -1)), "other")
        self.assertEqual(t.group((1, -1, -1, 1, 1, 1)), "other")

    def test_root_bounds(self):
        self.assertEqual(t.root_interval(Q(1, 4), 3), [Q(1, 2)] * 2)
        self.assertEqual(t.root_interval(Q(1, 2), 2), [Q(70, 100), Q(71, 100)])

    def test_device_rounding(self):
        b = t.bounds(Q(3, 2))
        self.assertEqual(b["min_devices"], 67)
        self.assertEqual(b["variance_bound_4096"], Q(1, 6144))
