"""Check interior optima, degenerate edges and unconstrained simplex mixtures."""

import unittest

import numpy as np
import rtm_trust_hull as h


class Hull(unittest.TestCase):
    def test_interior(self):
        p = np.array([0.0, 1.0, 0.0, 1.0])[:, None]
        q = np.array([0.5, 1.0, 0.5, 1.0])[:, None]
        val, w = h.maximize(p, q, 0)
        self.assertAlmostEqual(val[0], 1 / 3)
        self.assertAlmostEqual(w[1, 0], 1 / 3)
        inv, _ = h.maximize(1 - p, 1 - q, 1)
        np.testing.assert_allclose(inv, val)
        np.testing.assert_array_equal(h.maximize(p, p, 0)[0], [0.0])

    def test_random_mixtures(self):
        rng = np.random.default_rng(128701)
        p, q = rng.random((2, 4, 7, 11))
        for y in (0, 1):
            upper, w = h.maximize(p, q, y)
            for _ in range(200):
                a = np.moveaxis(rng.dirichlet(np.ones(4), size=(7, 11)), -1, 0)
                value = ((q * a).sum(0) - y) ** 2 - ((p * a).sum(0) - y) ** 2
                self.assertTrue((value <= upper + 1e-12).all())
            # KKT inequality on every direction to a vertex.
            a, b = (w * p).sum(0), (w * q).sum(0)
            self.assertLessEqual(np.max((q - b) * (b - y) - (p - a) * (a - y)), 1e-12)
