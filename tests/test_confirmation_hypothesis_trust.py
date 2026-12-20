import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_hypothesis_trust as s

p = s.policy


class ConvexTrust(unittest.TestCase):
    def test_mass(self):
        x = np.zeros((3, 4, 55))
        x[..., 0] = 1
        x[..., 1] = -2
        x[..., 8] = 3
        phi = p.basis(x)
        np.testing.assert_allclose(phi.sum(-1), 1)
        np.testing.assert_allclose(phi[..., 0], 0.25)
        self.assertTrue((phi >= 0).all())
        x[..., 7:] = 0
        np.testing.assert_allclose(p.basis(x)[..., 0], 0.75)
        x[..., 0] = 0
        with self.assertRaises(ValueError):
            p.basis(x)

    def test_projection(self):
        z = p.project(np.array([[0.0, 0.0, 0.0], [3.0, 0.3, 1.0], [0.6, 0.4, 0.3]]))
        np.testing.assert_allclose(
            z, [[1 / 3] * 3, [1.0, 0.0, 0.0], [0.5, 0.3, 0.2]], atol=1e-14, rtol=0
        )

    def test_known_optimum(self):
        target = np.array([[0.2, 0.3, 0.2, 0.1, 0.1, 0.1]])
        h = np.eye(5)
        q = target[:, 1:] + 0.05 * (target[:, 1:] + 1 - target[:, :1])
        r, gap, _ = p.solve(h, q, 0.05, tol=1e-11)
        self.assertLessEqual(gap, 1e-11)
        np.testing.assert_allclose(r, target, atol=1e-8, rtol=0)
        p0, _, _ = p.solve(h, q * 0, 0.05)
        np.testing.assert_allclose(p0, [[1, 0, 0, 0, 0, 0]])

    def test_gram_and_loss(self):
        rng = np.random.default_rng(5591)
        x = rng.random((3, 37, 6))
        ids = np.arange(37) % 9
        y = rng.integers(2, size=37)
        w = rng.random((3, 37))
        g, b = s.prev.moments(x, y, w, ids)
        z = rng.normal(size=(3, 9, 55))
        z[..., 0] = 1
        z[..., 20:] = 0
        phi = p.basis(z)
        h = np.zeros((5 * p.DIM, 5 * p.DIM))
        q = np.zeros((p.DIM, 5))
        p.aggregate((h, q), phi, g, b)
        for _ in range(3):
            beta = rng.dirichlet(np.ones(6), p.DIM)
            t = beta[:, 1:].ravel()
            v = np.einsum("rnk,rnk->rn", p.mix(phi, beta)[:, ids], x)
            delta = (w * ((v - y) ** 2 - (x[..., 0] - y) ** 2)).sum()
            self.assertAlmostEqual(delta, t @ h @ t - 2 * q.ravel() @ t, 12)

    def test_off_and_no_refresh(self):
        x = np.zeros((3, 2, 55))
        x[..., 0] = 1
        x[:, 1, 7] = 1
        views = [x] * 6 + [np.zeros_like(x)]
        views[-1][..., 0] = 1
        phi = list(s.transform(views))
        coef = np.zeros((8, p.DIM, 6))
        coef[..., 0] = 1
        coef[:, 13:, 0] = 0
        coef[:, 13:, 1] = 1
        _, r = s.decisions(phi, coef, np.array([0, 1]), np.array([0, 0]))
        self.assertEqual(r.shape, (10, 3, 2, 6))
        np.testing.assert_allclose(r[0, :, :, 1], np.tile([0, 0.5], (3, 1)))
        self.assertFalse(r[-2:, ..., 1].any())
        np.testing.assert_allclose(r.sum(-1), 1)
