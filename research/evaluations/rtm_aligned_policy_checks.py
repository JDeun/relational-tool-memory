"""Directional controls and outcome-swap symmetry for the within-request policy."""

import unittest

import numpy as np
import rtm_aligned_policy as study


class PolicyTests(unittest.TestCase):
    def test_bidirectional(self):
        p = np.array([0.4, 0.6, 0.6, 0.2, 0.2, 0.95, 0.05])
        u = np.array([0.4, 0.3, 0.3, 0.7, 0.7, 0.2, 0.8])
        r = np.array([0.7, 0.1, 0.8, 0.9, 0.1, 1.0, 0.0])
        result = study.policy(u, p, r)
        np.testing.assert_allclose(
            result["memory"], [0.4, 0.3, 0.6, 0.7, 0.2, 0.95, 0.05]
        )
        np.testing.assert_allclose(
            result["observation"], [0.4, 0.6, 0.8, 0.2, 0.1, 1.0, 0.0]
        )

    def test_random(self):
        rng = np.random.default_rng(106801)
        p, u, r = rng.uniform(size=(3, 40, 64))
        u[:, 0] = p[:, 0]
        pred = study.policy(u, p, r)
        for sign, name in ((1, "memory"), (-1, "observation")):
            delta = pred[name] - p
            self.assertTrue((sign * delta * (u - p) >= 0).all())
            self.assertTrue((delta * (r - p) >= 0).all())
            self.assertTrue((abs(delta) <= abs(r - p) + 1e-12).all())
            self.assertTrue((abs(delta) <= abs(u - p) + 1e-12).all())
