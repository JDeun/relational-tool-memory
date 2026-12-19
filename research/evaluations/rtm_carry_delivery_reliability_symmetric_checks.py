"""Test symmetric adjustments independently of the exponential increment formula."""

import unittest

import numpy as np
import rtm_carry_delivery_reliability_symmetric as audit


class SymmetricChecks(unittest.TestCase):
    def test_projection(self):
        state = np.array(
            [[0.03, 0.1, 0.9], [0.5, 0.2, 0.8], [0.96, 0.8, 0.4], [0.7, 0.9, 0.2]]
        )
        z, a, b = state.T
        keep = a + z * (b - a)
        y = np.array([0.0, 1.0, 1.0, 0.0])
        signs = np.array(
            [[1.0, -1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0], [1.0, -1.0, 1.0, 1.0]]
        )
        parts = audit.parts(signs, keep, state, y)
        ends = np.stack([a + (b - a) / (1 + np.exp(s) * (1 - z) / z) for s in [-1, 1]])
        radius = abs(ends - keep).min(0)
        delta = radius * np.array([1.0, -1.0, -1.0, 0.0])
        np.testing.assert_allclose(
            (keep - y) ** 2 - (keep + delta - y) ** 2, parts["full"], rtol=0, atol=1e-13
        )

    def test_grid(self):
        for linear, cost in [(0.0, 0.0), (-1.0, 2.0), (0.37, 0.25), (9.0, 1.0)]:
            row = audit.optimum(linear, cost)
            u = np.linspace(0, 1, 10001)
            self.assertAlmostEqual(row["upper"], (linear * u - cost * u * u).max())
