"""Validate margins, independence, permutation symmetry and retained association."""

import unittest

import numpy as np
from rtm_trust_margins import balance


class Margins(unittest.TestCase):
    def test_independent(self):
        p = np.array([0.2, 0.3, 0.5])
        t = np.tile([0.6, 0.1, 0.3], (3, 1))
        s, _ = balance(t, p)
        np.testing.assert_allclose(s, np.tile(p, (3, 1)), atol=1e-12, rtol=0)
        with self.assertRaises(AssertionError):
            balance(np.eye(3), p)

    def test_association(self):
        rng = np.random.default_rng(1303)
        p = rng.dirichlet(np.ones(7))
        t = rng.dirichlet(np.ones(7), size=7)
        s, _ = balance(t, p)
        np.testing.assert_allclose(p @ s, p, rtol=1e-12, atol=0)
        np.testing.assert_allclose(s.sum(1), 1, atol=1e-12, rtol=0)

        def odds(x):
            products = x[:, None, :, None] * x[None, :, None, :]
            return products / products.swapaxes(0, 1)

        np.testing.assert_allclose(odds(s), odds(t), atol=0, rtol=1e-12)
        order = rng.permutation(7)
        shuffled, _ = balance(t[order][:, order], p[order])
        np.testing.assert_allclose(shuffled, s[order][:, order], atol=1e-12, rtol=0)
        again, _ = balance(s, p)
        np.testing.assert_allclose(again, s, atol=1e-12, rtol=0)
