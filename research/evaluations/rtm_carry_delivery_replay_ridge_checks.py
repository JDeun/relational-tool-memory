"""Check the full interaction solver against a weighted least squares system."""

import unittest

import numpy as np
import rtm_carry_delivery_replay_ridge as ridge


class ReplayRidgeTests(unittest.TestCase):
    def test_augmented_solution(self):
        rng = np.random.default_rng(2006)
        x = rng.normal(size=(4, 9, 6, 2, 2, 8))
        p = rng.uniform(size=(4, 9, 6, 3))
        p[:, 0, :, 1] = p[:, 0, :, 0]
        y = rng.uniform(size=(4, 6))
        w = ridge.train.data.WEIGHT
        g, b = ridge.sufficient(x, p, y, w)
        u = ridge.features(x.reshape(-1, 2, 8))
        self.assertEqual(u.shape, (4 * 9 * 6 * 2, 81))
        d = p[..., 1:] - p[..., :1]
        weight = (w[None, :, None, None] * abs(d)).ravel()
        factor = (weight / weight.sum()) ** 0.5
        target = np.sign(d) * (y[:, None, :, None] - (p[..., 1:] + p[..., :1]) / 2)
        for lam in (1.0, 1e-4):
            z = np.vstack([factor[:, None] * u, lam**0.5 * np.eye(81)[1:]])
            rhs = np.r_[factor * target.ravel(), np.zeros(80)]
            expected = np.linalg.lstsq(z, rhs, rcond=None)[0]
            got = ridge.fit(g, b, lam)
            np.testing.assert_allclose(got, expected, rtol=0, atol=1e-11)

    def test_features_and_no_action(self):
        a = np.arange(16, dtype=float).reshape(1, 2, 8)
        v = ridge.features(a)
        np.testing.assert_array_equal(
            v[0, 17:].reshape(8, 8), np.outer(a[0, 0], a[0, 1])
        )
        x = np.broadcast_to(a, (1, 9, 4, 2, 2, 8))
        p = np.broadcast_to([0.5, 0.0, 1.0], (1, 9, 4, 3))
        s, c = ridge.predict(x, p, np.zeros((1, 81)))
        self.assertFalse(s.any() or c.any())
