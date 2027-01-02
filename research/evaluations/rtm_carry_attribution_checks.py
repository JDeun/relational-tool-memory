"""Compare common stage weights with exhaustive grids and degenerate cases."""

import unittest

import numpy as np
import rtm_carry_attribution as study


class AttributionChecks(unittest.TestCase):
    def test_known_solution(self):
        x = np.array([0.0, 0.0, 0.5, 0.5])
        y = np.array([0.0, 1.0, 1.0, 1.0])
        p = np.array([1.0, 1.0, 0.5, 0.5])
        g = np.arange(4) < 2
        r = study.oracle(x, p, y, {"a": g, "b": ~g, "empty": g & ~g}, 0.25)
        self.assertEqual(r["weights"], {"a": 0.5, "b": 0.0})
        self.assertAlmostEqual(r["upper"], 0.0)
        self.assertAlmostEqual(r["unrestricted"], 0.125)
        with self.assertRaises(AssertionError):
            study.oracle(x, p, y, {"a": g}, 0.25)

    def test_maximum_within_grid_resolution(self):
        rng = np.random.default_rng(1584)
        for _ in range(15):
            a, q = rng.random((2, 64))
            y = rng.integers(2, size=64)
            g = y.astype(bool)
            r = study.oracle(a, q, y, {"yes": g, "no": ~g}, 0.0)
            predictions = a + np.linspace(0, 1, 1001)[:, None] * (q - a)
            losses = (predictions - y) ** 2
            grid = -sum(losses[:, mask].sum(1).min() for mask in (g, ~g)) / len(a)
            self.assertGreaterEqual(r["upper"], grid)
            self.assertLess(r["upper"] - grid, 1e-6)
