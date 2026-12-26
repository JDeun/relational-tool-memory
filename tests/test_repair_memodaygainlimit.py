"""Check zero and shared decision boundaries, ties and the open final gain ray."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_memodaygainlimit_score as s


class TestGain(unittest.TestCase):
    def run_pair(self, a, b):
        return s.sweep(np.array([[a], [b]], float), np.array([[1], [0]]))

    def test_zero_boundary(self):
        roots, rows, checks, oracle = self.run_pair(2, -2)
        self.assertEqual(roots, [0])
        np.testing.assert_array_equal(rows[:, 4], [0, 1])
        self.assertEqual(oracle, 1)
        np.testing.assert_array_equal(checks[:, 0], [2, 2])

    def test_opposite_orientation(self):
        _, rows, _, oracle = self.run_pair(-4, 4)
        self.assertEqual(oracle, 0)
        np.testing.assert_array_equal(rows[:, 4], 0)

    def test_identical(self):
        for x in (0, 1, -1):
            roots, rows, _, oracle = self.run_pair(x, x)
            self.assertEqual(roots, [0])
            self.assertEqual(oracle, 0)
            np.testing.assert_array_equal(rows[:, 3:], 0)

    def test_shared_root(self):
        roots, rows, checks, _ = s.sweep(
            np.array([[2.0, -1.0], [1.0, -2.0]]), np.array([[1, 1], [0, 0]])
        )
        self.assertEqual(roots, [0, 3])
        np.testing.assert_array_equal(rows[:, 4], [0, 0, 1, 2])
        np.testing.assert_array_equal(checks[:, 4], [0, 1])

    def test_small_positive_and_tail(self):
        a = np.nextafter(1.0, np.inf)
        roots, rows, checks, oracle = self.run_pair(a, 1.0)
        self.assertEqual(roots[1], Fraction(2**53 + 1))
        np.testing.assert_array_equal(checks[:, 4], 0)
        self.assertEqual(rows[-1, 4], oracle)

    def test_threshold_at_one(self):
        _, _, checks, _ = self.run_pair(0.0, -1.0)
        np.testing.assert_array_equal(checks[:, 4], [0, 1])

    def test_reject_nan(self):
        with self.assertRaises(ValueError):
            self.run_pair(1, np.nan)
