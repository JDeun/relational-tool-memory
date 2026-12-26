"""Verify the delivery posterior by full enumeration and conditional independence."""

import unittest

import numpy as np
import rtm_carry_delivery_endpoint as study

run = study.run


class EndpointTests(unittest.TestCase):
    def test_prefix(self):
        rng = np.random.default_rng(2008)
        values = np.stack([rng.normal(size=510), rng.uniform(size=510)])
        n = 2 ** np.arange(2, 9)
        starts = n - 2
        loc = np.arange(7)
        bit = loc % 2
        candidate = loc + 1
        words = rng.integers(256, size=7)
        params = (loc, bit, candidate)
        a = study.posterior(values, starts, n, words, *params)
        b = study.posterior(values, starts, n, words ^ (256 - n), *params)
        np.testing.assert_array_equal(a, b)
        q = run.priors()[-1]
        for i, k in enumerate(n):
            idx = starts[i] + ((words[i] ^ run.IDS) % k)
            weight = q * (run.MASKS[:, loc[i]] == bit[i]) * np.exp(values[0, idx])
            z = weight @ run.MASKS[:, candidate[i]] / weight.sum()
            self.assertAlmostEqual(z, a[i, 0], places=12)
            self.assertAlmostEqual(
                weight @ values[1, idx] / weight.sum(), a[i, 3], places=12
            )
        with self.assertRaises(AssertionError):
            study.posterior(values, starts, n, words, loc, bit, loc)

    def test_flat_likelihood(self):
        values = np.full((2, 4), 0.5)
        a = study.posterior(
            values,
            np.zeros(2, int),
            np.full(2, 4),
            np.zeros(2, int),
            np.zeros(2, int),
            np.arange(2),
            np.ones(2, int),
        )
        np.testing.assert_allclose(a[:, 0], [7 / 120, 0.475], rtol=0, atol=1e-12)
        np.testing.assert_allclose(a[:, 1:], 0.5, rtol=0, atol=1e-12)

    def test_ties(self):
        scores = np.array([[0.5, 0.5], [0.6, 0.6], [0.3, 0.8]])
        mask = np.array([[True, True], [True, True], [True, False]])
        np.testing.assert_array_equal(study.choose(scores, mask), [0, 1, 0])
