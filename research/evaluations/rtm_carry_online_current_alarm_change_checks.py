"""R2312–2318. Causal relation differences and counting only active disagreements."""

import unittest

import numpy as np
import rtm_carry_online_current_alarm_change_score as run


class Change(unittest.TestCase):
    def test_revert(self):
        x = np.arange(3 * 2 * 8, dtype=float).reshape(3, 2, 8)
        x[2, 1] = x[0, 1]
        y = run.change.transform(x)
        np.testing.assert_array_equal(y[:, 0], x[:, 0])
        np.testing.assert_array_equal(y[1, 1], -y[2, 1])
        np.testing.assert_array_equal(np.cumsum(y[:, 1], axis=0), x[:, 1])
        x[1, 1] = x[0, 1]
        self.assertFalse(run.change.transform(x)[1:, 1].any())

    def test_causal(self):
        x = np.random.default_rng(2312).normal(size=(2, 9, 3, 2, 8))
        ref = run.change.transform(x)
        x[:, :, 2] += 99
        np.testing.assert_array_equal(run.change.transform(x)[:, :, :2], ref[:, :, :2])

    def test_opposition(self):
        off = np.ones((1, len(run.test.W), 3))
        z = np.stack([off] * 4)
        v = off.copy()
        v[..., 1:] = -1
        self.assertEqual(run.disagreement(z, off, v)["fraction"], 0)
        v[..., 0] = -1
        profile = run.disagreement(z, off, v)
        self.assertAlmostEqual(profile["fraction"], 1.0)
        np.testing.assert_allclose(profile["overrule"], [1, 1, 1])
