"""Closed-form reliability and strength checks."""

import unittest

import numpy as np
import rtm_carry_threshold as study


class StrengthChecks(unittest.TestCase):
    def test_grid(self):
        rng = np.random.default_rng(1591)
        grid = np.linspace(0, 1, 10001)
        for _ in range(15):
            p = rng.random((2, 2))
            p[0, 0] *= -1
            for r in (0.0, 0.25, 0.6, 0.85, 1.0):
                gain, a = study.optimum(p, r)
                x, y = p[0] * (1 - r) + p[1] * r
                scores = grid * (x - y * grid)
                self.assertGreaterEqual(gain + 1e-12, scores.max())
                self.assertLess(gain - scores.max(), 1e-8)
                self.assertAlmostEqual(gain, a * (x - y * a))

    def test_boundary(self):
        param = np.array([[-1.0, 1.0], [1.0, 1.0]])
        self.assertIsNone(study.threshold(param, 0.0625, True))
        self.assertAlmostEqual(study.threshold(param, 0.0625, False), 0.75)
        self.assertEqual(study.optimum(param, 1), (0.25, 0.5))
        self.assertEqual(study.optimum(np.zeros((2, 2)), 0.5), (0.0, 0.0))
