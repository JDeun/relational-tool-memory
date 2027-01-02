"""Validate the outcome-free bound and the subspace of direct approximations."""

import itertools
import unittest

import numpy as np
import rtm_trust_approx as study


class Approximation(unittest.TestCase):
    def test_bound(self):
        rng = np.random.default_rng(128501)
        for n in (1, 8):
            a, b = rng.random((2, n, 7))

            def moment(x):
                return np.stack([x.mean(0), (x**2).mean(0)], axis=-1)

            limit = study.bounds(moment(a), moment(b))
            losses = []
            for labels in itertools.product([0, 1], repeat=7):
                delta = ((b - labels) ** 2 - (a - labels) ** 2).mean(0)
                self.assertTrue(np.all(delta <= limit + 1e-12))
                losses.append(delta.mean())
            self.assertAlmostEqual(limit.mean(), max(losses), places=14)
        np.testing.assert_array_equal(study.bounds(moment(a), moment(a)), np.zeros(7))

    def test_subspaces(self):
        rng = np.random.default_rng(128502)
        x = rng.dirichlet(np.ones(8), size=(192, 2)) / 2
        for mode, limit in study.MODES.items():
            a = study.features(x, mode)
            self.assertEqual(np.linalg.matrix_rank(a, tol=1e-10), limit)
            self.assertFalse(study.features(x[:, [0, 0]], mode).any())
            self.assertFalse(study.features(x[:, [1, 1]], mode).any())
