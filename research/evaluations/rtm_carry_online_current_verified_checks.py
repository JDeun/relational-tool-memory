"""Regression checks for trusted confirmation and delayed access."""

import unittest

import numpy as np
import rtm_carry_online_current_verified_score as score

trial = score.trial


class Verified(unittest.TestCase):
    def test_delay(self):
        base = np.full((3, 64), 0.3)
        q = np.full((2, 3, 8, 64), 0.8)
        q[0, :, 1] = 0.4
        pred = trial.delayed(base, q, np.array([[1, 2, -1]]), np.array([[2, 62, 64]]))
        np.testing.assert_array_equal(pred[:, 0, 0, :4], 0.3)
        np.testing.assert_array_equal(pred[0, 0, 0, 4:], 0.4)
        np.testing.assert_array_equal(pred[1, 0, 0, 4:], 0.8)
        np.testing.assert_array_equal(pred[:, 0, 1:], 0.3)

    def test_weighted_condition(self):
        active = np.zeros((2, 9, 64), bool)
        active[0, 0, 0] = active[1, 1, 0] = True
        delta = np.ones_like(active, float)
        delta[1] *= -1
        result = score.after(delta, active, np.array([[2, 0], [0, 2]]))
        self.assertAlmostEqual(result["mean"], 7 / 9)
        np.testing.assert_allclose(result["bounds"], [-0.95, 0.95])

    def test_trusted_bit(self):
        # Every original string is equally likely. Forecast its first bit.
        steps = np.arange(56, 64)
        counts = 2 ** np.searchsorted(steps, np.arange(64), side="right")
        p = np.concatenate([np.arange(k) % 2 for k in counts])
        tree = np.vstack([np.zeros_like(p), p])
        prior = trial.mix.priors()[-1]
        main = trial.mix.integrate(tree, steps[None], prior[None])[0]
        base, q = trial.paths(tree, main, 0, steps, 1, np.array([0, 1, 3]), prior)
        np.testing.assert_allclose(base[:, 56], [0.9, 0.1, 0.1])
        np.testing.assert_allclose(q[0, :, 0, 56:], 0.9)
        np.testing.assert_allclose(q[1, :, 0, 56:], 1.0)
        np.testing.assert_array_equal(q[0, 0, 0], base[0])
