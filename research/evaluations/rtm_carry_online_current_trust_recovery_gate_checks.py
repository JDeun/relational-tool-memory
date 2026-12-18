"""Verify aggregation weights and the timing of the recovery-conditioned mixture."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_recovery_gate as trial


class RecoveryGate(unittest.TestCase):
    def test_centers(self):
        a = np.zeros((len(trial.centers.READ), 128, 9, 4, 4))
        a[:, :, 0, 2, 0] = np.arctanh(0.75)
        v = trial.centers.centers(a)
        np.testing.assert_allclose(v[:, 0], 0.75 * 0.5 / 4, atol=1e-13, rtol=0)
        np.testing.assert_array_equal(v[:, 1:], 0.0)

    def test_interpolation(self):
        r = np.random.default_rng(2512)
        raw = r.normal(size=(4, 3, 4))
        t = r.normal(size=(5, 14))
        x = r.normal(size=(4, 3, 64, 14))
        v = np.tanh(raw)
        mean = v.mean((0, 1))
        visible = np.arange(64) >= 3
        z = r.uniform(size=(4, 3, 64))
        z[..., 4] = 0.0
        z[..., 5] = 1.0
        a = trial.gate(z, v, mean, t, x, visible)
        blend = (1 - z[..., None]) * mean + z[..., None] * v[..., None, :]
        expected = 1 / (1 + np.exp(-np.sum(x * (t[0] + blend @ t[1:]), -1)))
        np.testing.assert_allclose(
            a, np.where(visible, expected, 0.0), rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(
            a[..., 5], trial.joint.predict(raw, t, x)[..., 5], rtol=0, atol=1e-13
        )
        z[..., 15:] = 1 - z[..., 15:]
        np.testing.assert_array_equal(
            a[..., :15], trial.gate(z, v, mean, t, x, visible)[..., :15]
        )

    def test_dimensions(self):
        self.assertEqual(len(set(trial.MAIN)), 12)
        self.assertNotIn("internal", trial.MAIN)
        self.assertIn("reverse", trial.MAIN)
        self.assertIn("relationOff", trial.MAIN)


if __name__ == "__main__":
    unittest.main()
