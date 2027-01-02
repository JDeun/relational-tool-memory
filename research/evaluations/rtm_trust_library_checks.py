"""Test conditional counts and the split between training evidence and future reads."""

import unittest

import numpy as np
import rtm_trust_library as lib


class Library(unittest.TestCase):
    def test_responsibilities(self):
        rng = np.random.default_rng(129101)
        a = rng.dirichlet(np.ones(3), 12)
        l = rng.uniform(0.01, 1, (12, 4))
        prior = rng.dirichlet(np.ones(4))
        m, trace = lib.em(a, l, prior, 1.0)
        ref = np.tile(prior, (3, 1))
        for _ in range(64):
            post = a[:, :, None] * ref[None] * l[:, None, :]
            post /= post.sum((1, 2), keepdims=True)
            ref = post.sum(0) + prior
            ref /= ref.sum(1, keepdims=True)
        np.testing.assert_allclose(m, ref, atol=1e-13, rtol=0)
        self.assertGreater(trace[-1], trace[0])
        np.testing.assert_allclose(
            lib.em(a, l * rng.uniform(0.01, 1, (12, 1)), prior, 1.0)[0],
            m,
            atol=1e-13,
            rtol=0,
        )

    def test_singleton_and_unseen(self):
        a = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        p = np.array([0.8, 0.2])
        m, _ = lib.em(a, np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]), p, 2.0)
        np.testing.assert_allclose(m, [[0.52, 0.48], p])
        n, _ = lib.em(a, np.ones((3, 2)), p, 1.0)
        np.testing.assert_allclose(n, [p, p])

    def test_exclusion(self):
        p = np.array([0.3, 0.7])
        inside = np.array([False, True, True, False])
        x = np.array([[0.9, 0.1], [0.1, 0.8], [0.5, 0.6], [0.3, 0.4]])
        a, l = lib.atoms(p, x, inside)
        x[inside] = 1
        u, v = lib.atoms(p, x, inside)
        np.testing.assert_array_equal(a, u)
        self.assertFalse(np.array_equal(l, v))
        x[~inside] = 1
        s, t = lib.atoms(p, x, inside)
        np.testing.assert_array_equal(v, t)
        np.testing.assert_allclose(s, p)
