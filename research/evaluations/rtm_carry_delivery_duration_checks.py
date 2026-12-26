"""Separate the first and subsequent effects without changing the chosen record."""

import unittest

import numpy as np
import rtm_carry_delivery_duration as study


class DurationTests(unittest.TestCase):
    def test_record_identity(self):
        impact = np.array(
            [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [-1.0, -1.0, 10.0, 11.0, 12.0, 13.0]]
        )
        idx = np.array([[0, 2, 4], [1, 3, 5]])
        slots = np.array([[0, 0], [1, 0]])
        first, total = study.suffix(impact, idx, np.array([0, 1]), slots)
        np.testing.assert_array_equal(first, [[0, 1], [10, 3]])
        np.testing.assert_array_equal(total, [[6, 9], [22, 8]])
        with self.assertRaises(AssertionError):
            study.suffix(impact, idx, np.array([0, 1]), slots + 1)

    def test_expected_reduction(self):
        for a, b in ((0.0, 1.0), (0.9, 0.1), (0.5, 0.5)):
            for z in (0, 0.1, 0.5, 0.9, 1):
                m = (1 - z) * a + z * b
                diff = 0
                for mass, p in ((1 - z, a), (z, b)):
                    for prob, y in ((1 - p, 0), (p, 1)):
                        diff += mass * prob * ((m - y) ** 2 - (p - y) ** 2)
                self.assertAlmostEqual(diff, (m - a) * (b - m))
