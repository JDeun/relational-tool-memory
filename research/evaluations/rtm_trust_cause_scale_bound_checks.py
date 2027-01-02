"""Small exhaustive checks of the R1782 relaxation."""

import unittest

import numpy as np
import rtm_trust_cause_scale_bound as bound


class OracleChecks(unittest.TestCase):
    def test_distinct_branches_and_paths(self):
        p = np.array([[[0.0, 0.0], [1.0, 1.0]], [[1.0, 1.0], [0.0, 0.0]]])
        a = np.array([[0.0, 0.5, 1.0]] * 2)
        y = np.array([0.0, 1.0])
        f, o, r = bound.bounds(p, y, a, np.array([0.25, 0.5, 0.25]))
        np.testing.assert_array_equal(f, np.full((2, 2), 0.375))
        np.testing.assert_array_equal(o, [0.125, 0.125])
        np.testing.assert_array_equal(r, [0, 0])

    def test_convex_mixture_dominated(self):
        rng = np.random.default_rng(1782)
        p = rng.random((9, 2, 10))
        a = rng.random((10, 4))
        y = rng.integers(0, 2, 10)
        weights = rng.dirichlet(np.ones(9))
        mixed = np.einsum("i,ijk->jk", weights, p)
        f, o, r = bound.bounds(np.concatenate([p, mixed[None]]), y, a, np.ones(4) / 4)
        self.assertTrue(np.all(r <= o + 1e-12))
        self.assertTrue(np.all(o <= f[-1] + 1e-12))
        _, ori, rel = bound.bounds(p, y, a, np.ones(4) / 4)
        np.testing.assert_allclose(ori, o)
        np.testing.assert_allclose(rel, r)

    def test_nonbinary(self):
        with self.assertRaises(AssertionError):
            bound.extremes(np.ones((2, 2, 1)), np.array([0.5]))
