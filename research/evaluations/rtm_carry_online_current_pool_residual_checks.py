"""Checks for weighted projection and clipped, folded trust corrections."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_residual_score as run

fit = run.residual


class Residual(unittest.TestCase):
    def test_weighted_projection(self):
        rng = np.random.default_rng(257701)
        x = rng.normal(size=(96, 10))
        x[:, 9] = x[:, 1] - x[:, 2]
        x[:, 8] = 1e-14 * x[:, 8]
        z = rng.normal(size=(96, 6))
        scale = rng.normal(size=(96, 1))
        scale[:7] = 0
        a = x * scale
        b = z * scale
        inverse, s, rank = fit.projection(a)
        p = inverse @ b
        self.assertEqual(rank, 8)
        self.assertGreater(s[0], 0)
        np.testing.assert_allclose(
            p, np.linalg.lstsq(a, b, rcond=1e-10)[0], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(a.T @ (b - a @ p), 0, atol=1e-11, rtol=0)
        np.testing.assert_allclose(a @ inverse @ a, a, atol=1e-12, rtol=0)

    def test_duplicate(self):
        rng = np.random.default_rng(257702)
        x = rng.normal(size=(110, 70))
        z = x[:, 14:]
        p = fit.projection(x)[0] @ z
        common = rng.random(110)
        theta = fit.ridge(z - x @ p, rng.normal(size=110), 0.5)
        a, _, _ = fit.correction(common, x, z, p, theta)
        np.testing.assert_allclose(a, common, atol=1e-12, rtol=0)

    def test_fold(self):
        rng = np.random.default_rng(257703)
        features = rng.normal(size=(2, 3, 7, 14))
        read = rng.normal(size=(2, 3, 4))
        for n in [70, 56]:
            c = rng.normal(size=n)
            ref = fit.design(features, read)[..., -n:] @ c
            np.testing.assert_allclose(
                run.fold(features, read, c), ref, atol=1e-12, rtol=0
            )

    def test_two_clips(self):
        x = np.eye(2)
        z = np.array([[0.25], [-0.25]])
        common = np.clip(1 + x @ np.array([-2.0, 1.0]), 0, 1)
        pred, _, _ = fit.correction(common, x, z, np.zeros((2, 1)), np.ones(1))
        np.testing.assert_array_equal(pred, [0.25, 0.75])

    def test_ridge(self):
        rng = np.random.default_rng(257704)
        a = rng.normal(size=(17, 7))
        y = rng.normal(size=17)
        r = fit.ridge(a, y, 0.25)
        ref = np.linalg.lstsq(
            np.vstack([a, 0.5 * np.eye(7)]), np.r_[y, np.zeros(7)], rcond=None
        )[0]
        np.testing.assert_allclose(r, ref, atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
