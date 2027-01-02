"""R966 quadratic gain bound."""

import unittest

import numpy as np
from rtm_retention_signal import optimum


class RetentionSignalChecks(unittest.TestCase):
    def test_identical_paths(self):
        x = np.asarray([0.2, 0.3])
        result = optimum(x, x, np.ones_like(x))
        self.assertEqual(result["bestGain"], 0)
        self.assertEqual(result["alpha"], 0)

    def test_interior_and_clipping(self):
        y = np.array([1.0, 0.0])
        for a, c in (
            ([0.6, 0.7], [0.1, 0.2]),
            ([0.5, 0.5], [0.8, 0.2]),
            ([0.8, 0.2], [0.5, 0.5]),
        ):
            a, c = np.array(a), np.array(c)
            result = optimum(a, c, y)
            grid = np.linspace(0, 1, 10001)[:, None]
            curve = ((a - y) ** 2 - (a + grid * (c - a) - y) ** 2).mean(1)
            self.assertAlmostEqual(result["bestGain"], curve.max(), places=8)
