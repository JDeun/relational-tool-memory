"""Verify the online comparison on exact small mixtures and extreme likelihoods."""

import itertools
import unittest

import numpy as np
import rtm_trust_relevance as t


class Relevance(unittest.TestCase):
    def test_hidden_states(self):
        q = np.array([[0.1, 0.4], [0.3, 0.5], [0.6, 0.2], [0.2, 0.9]])
        w, r = t.calculate(q, np.arange(4), "learn")
        for n in range(1, 5):
            for j in range(2):
                emissions = np.r_[q[: n - 1, -1], q[n - 1, j]]
                total = np.zeros((2, 2))
                for model in (0, 1):
                    for labels in itertools.product((0, 1), repeat=n):
                        mass = (
                            np.prod(np.where(labels, emissions, 1 - emissions)) * 0.25
                        )
                        for a, b in itertools.pairwise(labels):
                            mass *= (31 / 32 if a == b else 1 / 32) if model else 0.5
                        total[model, labels[-1]] += mass
                self.assertAlmostEqual(total[:, 1].sum() / total.sum(), w[n - 1, j])
            self.assertAlmostEqual(total[1].sum() / total.sum(), r[n - 1, 1])

    def test_prefix(self):
        rng = np.random.default_rng(1273)
        q = rng.uniform(0.01, 0.99, (17, 30))
        x = q.copy()
        x[11:] = 0.1
        x[10, 15:] = 0.99
        for mode in ("learn", "relax", "fixed"):
            first, _ = t.calculate(q, np.arange(17), mode)
            second, _ = t.calculate(x, np.arange(17), mode)
            np.testing.assert_array_equal(first[:10], second[:10])
            np.testing.assert_array_equal(first[10, :15], second[10, :15])
            repeated, _ = t.calculate(q[:, [-1]], np.arange(17), mode)
            np.testing.assert_array_equal(first[:, -1], repeated[:, 0])

    def test_nodata(self):
        a, r = t.calculate(np.full((600, 8), 0.5), np.arange(600), "learn")
        np.testing.assert_allclose(a, 0.5)
        np.testing.assert_allclose(r, 0.5)
