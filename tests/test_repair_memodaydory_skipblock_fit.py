import unittest

import numpy as np
from rtm_repair_memodaydory_skipblock_fit import _multi, estimate, orthogonal, train


class ResidualTests(unittest.TestCase):
    def test_closed_form_and_basis(self):
        rng = np.random.default_rng(987411)
        x, t = rng.normal(size=(2, 8, 8, 7))
        u = x / np.linalg.norm(x, axis=2, keepdims=True)
        xx = u.reshape(64, 7)
        expected = np.linalg.solve(xx.T @ xx + np.eye(7), xx.T @ t.reshape(64, 7))
        np.testing.assert_allclose(_multi(u, t), expected, rtol=1e-11, atol=1e-11)
        q = rng.standard_normal((8, 4))
        p = orthogonal(u, q)
        np.testing.assert_allclose((p * u).sum(axis=-1), 0, atol=1e-12)
        np.testing.assert_allclose(orthogonal(u, -q), -p)
        with self.assertRaises(ValueError):
            orthogonal(u, q.T)

    def test_caps_and_exchange(self):
        rng = np.random.default_rng(987412)
        h, k, z = rng.standard_normal((3, 8, 8, 7))
        y = rng.random((8, 8)) > 0.5
        fit = train(h, k, z, y)
        ids = np.arange(8) ^ 1
        a, b, q = estimate(h[0], fit)
        c, d, r = estimate(h[0, ids], fit)
        np.testing.assert_allclose(a[ids], c, atol=1e-13)
        np.testing.assert_allclose(b[ids], d, atol=1e-13)
        np.testing.assert_allclose(q, r, atol=1e-13)
        for mat, cap in ((a, 0.5), (b, 0.05)):
            self.assertTrue(
                (
                    np.linalg.norm(mat, axis=1)
                    <= cap * np.linalg.norm(h[0], axis=1) + 1e-12
                ).all()
            )
        with self.assertRaises(ValueError):
            train(h * 0, k, z, y)
