"""Tests of the independent and constrained response models."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_separate_score as run

fit = run.fit


class Separate(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(260101)
        self.x = self.rng.normal(size=(100, 6))
        self.inv, _, _ = fit.base.projection(self.x)
        self.z = self.rng.normal(size=(100, 8))
        self.t = self.rng.normal(size=100)

    def test_tied_equivalence(self):
        a, b = np.hsplit(self.z, 2)
        p, w, _, lam = fit.solve(self.x, self.inv, a + b, self.t, 0.3, "tied")
        self.assertEqual(lam, 0.6)
        # Duplicate the latent coefficient through a constraint matrix.
        u = self.z - self.x @ (self.inv @ self.z)
        c = np.vstack([np.eye(4)] * 2)
        ref = np.linalg.lstsq(
            np.vstack([u @ c, np.sqrt(0.3) * c]), np.r_[self.t, np.zeros(8)], rcond=None
        )[0]
        np.testing.assert_allclose(w, ref, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            (a + b - self.x @ p) @ w, u @ c @ w, rtol=0, atol=1e-12
        )

    def test_exchange(self):
        def flip(z):
            return np.roll(z, 4, axis=-1)

        p, w, _, _ = fit.solve(self.x, self.inv, self.z, self.t, 0.3, "internal")
        q, v, _, _ = fit.solve(self.x, self.inv, flip(self.z), self.t, 0.3, "internal")
        np.testing.assert_allclose(v, flip(w), rtol=0, atol=1e-12)
        np.testing.assert_allclose(q, flip(p), rtol=0, atol=1e-12)

    def test_one_zero(self):
        z = self.z.copy()
        z[:, 4:] = 0
        p, w, _, _ = fit.solve(self.x, self.inv, z, self.t, 0.3, "internal")
        self.assertFalse(w[4:].any())
        self.assertFalse(p[:, 4:].any())
        ref = fit.base.ridge((z - self.x @ p)[:, :4], self.t, 0.3)
        np.testing.assert_allclose(ref, w[:4], rtol=0, atol=1e-12)

    def test_paired_read(self):
        features = self.rng.normal(size=(8, 2, 12, 14))
        parts = tuple(self.rng.normal(size=(8, 2, 4)) for _ in range(2))
        w = self.rng.normal(size=112)
        np.testing.assert_allclose(
            run.fold_parts(features, parts, w),
            fit.design(features, parts) @ w,
            rtol=0,
            atol=1e-12,
        )
        with self.assertRaises(AssertionError):
            run.fold_parts(features, parts, w[:56])


if __name__ == "__main__":
    unittest.main()
