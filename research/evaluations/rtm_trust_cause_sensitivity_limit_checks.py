"""Oracle checks with nested state choices and an independent scalar grid."""

import unittest

import numpy as np
import rtm_trust_cause_sensitivity_limit as bound


class Limits(unittest.TestCase):
    def test_grid(self):
        rng = np.random.default_rng(1763)
        a = rng.uniform(0, 1, 100)
        b = rng.uniform(-1, 1, 100)
        w, g = bound.optimum(a, b)
        grid = np.linspace(0, 1, 20001)[:, None]
        maximum = -(grid * (grid * a + b)).min(0)
        np.testing.assert_allclose(g, maximum, rtol=0, atol=7e-10)
        self.assertTrue(((w >= 0) & (w <= 1)).all())

    def test_shared(self):
        y = np.zeros((8, 4, 1))
        mass = np.array([0.25, 0.75])
        p = np.full((8, 4, 2), 0.5)
        target = np.broadcast_to([0.0, 1.0], p.shape)
        result = bound.ceilings(p, target, y, mass)
        self.assertEqual(result["gain"]["request"], 0)
        self.assertEqual(result["gain"]["path"], 0.0625)
        self.assertEqual(bound.ceilings(p, p, y, mass)["gain"]["path"], 0)
