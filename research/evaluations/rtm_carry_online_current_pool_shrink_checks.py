"""Tests for extrema of the worst gain across trust settings."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_shrink as run


class Shrinkage(unittest.TestCase):
    def test_intersection(self):
        result = run.optimum([(1.0, 1.0), (0.6, 0.2)])
        self.assertAlmostEqual(result["lambda"], 0.5)
        self.assertAlmostEqual(result["gain"], 0.25)
        result = run.optimum([(1.2, 1.0), (0.6, 0.2)])
        self.assertAlmostEqual(result["lambda"], 0.75)
        self.assertAlmostEqual(result["gain"], 0.3375)

    def test_limits(self):
        for x in (0.0, -1.0):
            self.assertEqual(run.optimum([(1.0, 1.0), (x, 1.0)])["lambda"], 0.0)
        self.assertEqual(run.optimum([(0, 0)])["gain"], 0.0)
        self.assertEqual(run.optimum([(3.0, 1.0)])["lambda"], 1.0)
        self.assertEqual(run.optimum([(1.0, 2.0)])["lambda"], 0.25)

    def test_grid(self):
        rng = np.random.default_rng(255401)
        grid = np.linspace(0, 1, 10001)
        for _ in range(30):
            u = rng.random((8, 2))
            result = run.optimum(u)
            lower = (grid[:, None] * (u[:, 0] - grid[:, None] * u[:, 1])).min(1).max()
            self.assertLessEqual(lower - 1e-14, result["gain"])
            self.assertLessEqual(result["gain"], lower + 0.0002)


if __name__ == "__main__":
    unittest.main()
