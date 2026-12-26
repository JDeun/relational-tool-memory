"""Enumerate the extrema independently, including ties, inactive and flat terms."""

import unittest
from itertools import pairwise

import numpy as np
import rtm_timing_scale as study


def brute(a, c, z):
    points = [0.0] + sorted(set((c[a > 0] / a[a > 0]).tolist()))
    choices = points.copy()
    for low, high in pairwise(points):
        active = a * (low + high) / 2 < c
        if np.any(a[active]):
            x = a[active]
            choices.append(np.clip(x @ z[active] / (2 * (x @ x)), low, high))
    return max(study.gain(a, c, z, v) for v in choices)


class ScalingChecks(unittest.TestCase):
    def test_all_intervals(self):
        rng = np.random.default_rng(112601)
        for _ in range(100):
            a, c = rng.integers(0, 5, size=(2, 10)) / 10
            z = rng.uniform(-2, 2, size=a.shape)
            alpha, best = study.optimum(a, c, z)
            self.assertAlmostEqual(best, brute(a, c, z), places=13)
            self.assertGreaterEqual(alpha, 0.0)

    def test_degenerate(self):
        a = np.array([1.0, 0.0, 1.0])
        h = np.ones(3)
        self.assertEqual(study.optimum(a, h, -h), (0.0, 0.0))
        self.assertEqual(study.optimum(a, h, 2 * h), (1.0, 2 / 3))
        self.assertEqual(study.optimum(a, h * 0, h), (0.0, 0.0))
        self.assertEqual(study.optimum(a, h, h), (0.5, 1 / 6))

    def test_holdout(self):
        x = np.ones((3, 16)) * 0.5
        y = np.ones_like(x)
        row = study.evaluate(x, y, x + 0.1, x + 0.2, x + 0.1)
        y[0] = 0
        alt = study.evaluate(x, y, x + 0.1, x + 0.2, x + 0.1)
        k = next(iter(row))
        self.assertEqual(row[k]["transferScale"], alt[k]["transferScale"])
        self.assertNotEqual(row[k]["oracleScale"], alt[k]["oracleScale"])
