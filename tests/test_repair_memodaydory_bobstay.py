"""Small independent fixtures for count thresholds and repeated observations."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_bobstay as b


class Bobstay(unittest.TestCase):
    def test_integer_recurrence(self):
        self.assertEqual(list(b.masses(3, F(1, 3))), [8, 12, 6, 1])
        self.assertEqual(list(b.masses(2, F(0))), [1, 0, 0])
        self.assertEqual(list(b.masses(2, F(1))), [0, 0, 1])
        self.assertEqual(b.selection(3, F(1, 3), (1, 2)), F(2, 3))

    def test_strict_tails(self):
        self.assertEqual(b.cutoffs(1, F(1, 40), F(39, 40)), (2, -1))
        self.assertEqual(b.cutoffs(2, F(1, 100), F(99, 100)), (1, 1))
        self.assertEqual(b.selection(2, F(1, 3), (2, 1)), 0)

    def test_unattainable_counts(self):
        self.assertEqual(b.matched_window((3, 7), 2), (2, 3))
        self.assertEqual(b.matched_window((2, 2), 3), (1, 0))
        self.assertEqual(b.matched_window((1, 3), 1), (1, 3))

    def test_value_and_strict_error_differ(self):
        record = b.outcome(F(1, 4), F(1, 4), F(1, 2), F(1, 2))
        self.assertEqual(record["expectedNet"], 5 / 16)
        self.assertEqual(record["harmfulSwitch"], 0)
        self.assertEqual(record["failsStrictSuperiority"], 1 / 4)
        self.assertTrue(record["exceedsAlpha"])

    def test_tiny_is_distinct_from_zero(self):
        self.assertIsNone(b._tiny_tail(F(1)))
        self.assertIsNone(b._tiny_tail(F(0)))
        small = F(1, 10**400)
        self.assertEqual(b._tiny_tail(small), {"switch": "1.0000000000E-400"})
        self.assertEqual(b._tiny_tail(1 - small), {"noSwitch": "1.0000000000E-400"})
