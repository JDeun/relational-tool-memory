"""Check minimum answer changes by exhaustive enumeration on small arrays."""

import unittest
from itertools import combinations

import numpy as np
from rtm_repair_span_minimum import minimum
from rtm_repair_span_necessary import top


class MinimumTest(unittest.TestCase):
    def test_thresholds(self):
        for row in ([0.125, 0.25, 0.25, 0, 0.125], [0, 0, 0], [0.1, 0.15, 0.2, 0.05]):
            x = np.array(row)
            exact = [max(map(sum, combinations(x, k))) for k in range(len(row) + 1)]
            for k, value in enumerate(exact):
                self.assertAlmostEqual(value, top(x, k))
            for need in [*exact, -0.01, 0.112, 0.3, 0.36, 1.0, 1.0e-11]:
                found = next(
                    (i for i, y in enumerate(exact) if y >= need - 1.0e-12), -1
                )
                self.assertEqual(minimum(x, need), found)

    def test_rejects_negative_gain(self):
        with self.assertRaises(ValueError):
            minimum(np.array([0, -1]), 0)

    def test_unavailable_does_not_count(self):
        full = np.array([1.0, 0.01, 0.02, 0.0])
        available = np.array([False, True, True, False])
        self.assertEqual(minimum(full * available, 0.04), -1)
        self.assertEqual(minimum(full * available, 0.03), 2)
