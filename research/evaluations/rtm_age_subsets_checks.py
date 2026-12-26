"""Checks for causal prefixes, exact subset effects and the verification policy."""

import unittest

import numpy as np
import rtm_age_active_limit as limit
import rtm_age_active_signal as channel
import rtm_age_shapley as effects


class SubsetTests(unittest.TestCase):
    def test_interactions(self):
        idx = np.arange(256)
        standalone = (idx & 1) > 0
        pair = (idx & 6) == 6
        triple = (idx & 56) == 56
        gains = 0.1 * standalone + 0.4 * pair - 0.3 * triple
        loss = (1 - gains)[None, :, None]
        np.testing.assert_allclose(
            effects.allocate(loss).ravel(),
            [0.1, 0.2, 0.2, -0.1, -0.1, -0.1, 0.0, 0.0],
            atol=1e-12,
            rtol=0,
        )

    def test_leakage(self):
        steps = 1 + 8 * np.arange(8)
        pred = np.zeros((256, 64))
        pred[128:, 57:] = 0.2
        effects.replay.check(steps, pred, pred[-1])
        pred[128:, 56] = 0.1
        with self.assertRaises(AssertionError):
            effects.replay.check(steps, pred, pred[-1])

    def test_policy_prefix(self):
        train = np.full((3, 64), 0.5)
        x = np.zeros((1, 64))
        x[0, 10] = 0.6
        plan = channel.stop(train, x)
        self.assertEqual(plan["steps"][0][:2], [7, 10])
        x[0, 11:] = 1
        self.assertEqual(channel.stop(train, x)["steps"][0][:2], [7, 10])

    def test_signal(self):
        z = np.zeros((1, 64, 4, 2))
        z[:, :, 0, 0] = 0.75
        z[:, :, 1, 1] = 0.25
        x = np.concatenate((z, z), axis=2).reshape(1, 64, 16) / 2
        p, q, _, _, u, v, var = channel.signal(x, 0.5)
        for field in (q, u, v):
            np.testing.assert_array_equal(p, field)
        self.assertFalse(var.any())
        *_, u, v, var = channel.signal(x, 1)
        self.assertTrue((u == 1).all() and (v == 0).all() and (var == 0.1875).all())

    def test_constant_bound(self):
        w, loss, gap, _ = limit.solve(np.array([[0.2, 0.2], [-0.2, -0.2], [0.4, 0.4]]))
        self.assertLess(loss + gap, 1e-12)
        self.assertAlmostEqual(w.sum(), 1.0)
