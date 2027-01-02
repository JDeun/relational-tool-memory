"""Check hypothetical and observable weights and the identity under zero score."""

import unittest

import numpy as np
import rtm_carry_online_current_valid as trial


class ValidityTests(unittest.TestCase):
    def test_reweight(self):
        mass = np.array([[0.2, 0.4, 0.3, 0.1], [0.2, 0.1, 0.3, 0.4]])
        hit = mass * np.array([0.2, 0.7, 0.3, 0.1])
        p = hit.sum(-1)
        change = np.array([True, False])
        q = trial.diagnostic(mass, hit, p, change)
        w = np.ones_like(mass)
        w[:, 1] = np.exp([1.0, -1.0])
        np.testing.assert_allclose(
            q, (w * hit).sum(-1) / (w * mass).sum(-1), rtol=0, atol=1e-14
        )
        obs = trial.forecasts(mass, hit, p, change, np.zeros((3, 2)))
        np.testing.assert_array_equal(obs[:3], np.broadcast_to(p, (3, 2)))
        np.testing.assert_array_equal(obs[:, 1], p[1])
        self.assertAlmostEqual(q[0], obs[4, 0])

    def test_extreme_masses(self):
        m = np.eye(4)
        h = 0.25 * m
        p = h.sum(-1)
        qs = trial.forecasts(m, h, p, np.ones(4, bool), np.ones((3, 4)))
        np.testing.assert_allclose(qs, 0.25, atol=1e-14, rtol=0)
