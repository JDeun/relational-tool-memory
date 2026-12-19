"""Analytic and exhaustive checks of the paired forecast projection."""

import unittest

import numpy as np
import rtm_trust_receipt_project as study


class ProjectionTests(unittest.TestCase):
    def test_constant(self):
        x = np.array([[[0.2], [0.9]]])
        m = np.array([0.4])
        p, h = study.project(
            x, (m, np.zeros((2, 1)), np.array([[0.7], [0.3]]), np.array([1.5]))
        )
        np.testing.assert_array_equal(h, 1.0)
        np.testing.assert_array_equal(p, 0.4)

    def test_clipping(self):
        m = np.array([0.5])
        b = np.array([[0.2], [-0.2]])
        q = np.array([[0.5], [0.5]])
        x = np.array([[[0.0], [1.0]], [[1.0], [0.0]], [[0.6], [0.4]]])
        _, h = study.project(x, (m, b, q, np.array([1.25])))
        np.testing.assert_allclose(h.ravel(), [0, 1.25, 0.5])

    def test_grid_and_swap(self):
        rng = np.random.default_rng(181701)
        q = rng.dirichlet([2, 2], size=19).T
        z = rng.dirichlet(np.ones(8), size=(3, 19))
        z[2] = (q[..., None] * z[:2]).sum(0)
        x = rng.random((3, 2, 19))
        for e in study.RATES:
            args = study.components(z, q, e)
            m, b, c, cap = args
            p, h = study.project(x, args)
            alt, g = study.project(
                x[:, ::-1], study.components(z[[1, 0, 2]], q[::-1], e)
            )
            np.testing.assert_allclose(alt[:, ::-1], p)
            np.testing.assert_allclose(h, g)
            t = np.linspace(0, 1, 1001)[:, None, None] * cap
            grid = m + t * b
            loss = (c * (grid[:, None] - x) ** 2).sum(2).min(0)
            optimum = (c * (p - x) ** 2).sum(1)
            self.assertTrue((optimum <= loss + 1e-13).all())
            np.testing.assert_allclose(loss, optimum, atol=1e-6, rtol=0)
