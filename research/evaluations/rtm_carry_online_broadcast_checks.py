"""Past-only influence in all-cohort restoration."""

import unittest

import numpy as np
import rtm_carry_online_broadcast as trial


class BroadcastTests(unittest.TestCase):
    def test_prefix(self):
        steps = np.arange(3, 59, 7)[None, :]
        x = np.arange(1, 17, dtype=float).reshape(1, 2, 8) / 100
        for last in (True, False):
            z = trial.weights(x, steps, last)
            for t in range(64):
                n = int((steps <= t).sum())
                begin = n - 1 if n and last else 0
                np.testing.assert_allclose(
                    z[..., t], np.tanh(x[..., begin:n].sum(-1)), atol=1e-14
                )
            x2 = x.copy()
            x2[..., 3:] *= -2
            t = steps[0, 3]
            np.testing.assert_array_equal(
                z[..., :t], trial.weights(x2, steps, last)[..., :t]
            )

    def test_reweight(self):
        cells = np.array([0.1, 0.3, 0.2, 0.4])
        for s in (-1.0, 0.0, 1.0):
            q = cells * np.array([np.exp(s), np.exp(s), 1.0, 1.0])
            self.assertAlmostEqual(
                trial.project(s, 0.4, 0.1, 0.3), (q[0] + q[2]) / q.sum()
            )
