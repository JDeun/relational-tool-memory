"""Cross-fold separation, exchange symmetry and additive loss attribution."""

import unittest

import numpy as np
import rtm_timing_swap_score as score

study = score.study


class BoundedSwapChecks(unittest.TestCase):
    def test_folds(self):
        rng = np.random.default_rng(112501)
        a, c = [rng.random((3, 128, 3, 2)) for _ in range(2)]
        phi = study.design(a, c)
        np.testing.assert_allclose(study.design(a * 3, c / 4), phi, atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            study.design(np.roll(a, 1, -2), np.roll(c, 1, -2)),
            np.roll(phi, 1, -2),
            atol=1e-14,
            rtol=0,
        )
        self.assertEqual(np.linalg.matrix_rank(phi.reshape(-1, 36), tol=1e-10), 30)
        np.testing.assert_array_equal(study.design(a, a), 0.0)
        s = phi @ rng.normal(size=36)
        fitted, stats = study.imitation.fit(phi, s)
        self.assertTrue(all(r["rank"] == 30 for r in stats))
        np.testing.assert_allclose(fitted, s, atol=1e-12, rtol=0)
        s[0] += rng.normal(size=s[0].shape)
        other, _ = study.imitation.fit(phi, s)
        np.testing.assert_allclose(fitted[0], other[0], atol=1e-12, rtol=0)
        self.assertGreater(abs(other[1:] - fitted[1:]).max(), 0.001)

    def test_symmetry(self):
        rng = np.random.default_rng(112402)
        law = rng.dirichlet(np.ones(6), size=200).reshape(200, 3, 2)
        s, a = study.split(rng.uniform(-1, 1, size=200))
        p = study.project(law, s, a)
        r = study.project(law[..., ::-1], -s, a)
        np.testing.assert_allclose(p + r, 1, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(study.project(law, s, 0.0), law[..., 1].sum(-1))

    def test_attribution(self):
        x = np.arange(20) / 20.0
        a, b = score.contributions(x, x, x / 3, x / 3)
        np.testing.assert_array_equal(a, 0)
        np.testing.assert_allclose(b, x - x / 3)
        a, b = score.contributions(x, x, x, x / 2)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(a, x / 4)
