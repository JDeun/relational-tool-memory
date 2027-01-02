"""Synthetic tests against an explicit 256-world posterior."""

import unittest
from itertools import product
from math import comb

import numpy as np
from rtm_repair_memodayprobevalue_direct import expected, posterior


def enumerate_worlds(h, a, y, rates):
    states = np.array(list(product((-1, 1), repeat=8)))
    matches = (states == h).sum(-1)
    prior = np.mean(
        [
            prob**matches * (1 - prob) ** (8 - matches)
            for r in rates
            for prob in (r, 1 - r)
        ],
        axis=0,
    )
    errors = (states[:, a[: len(y)]] != y).sum(-1)
    likelihood = np.array([comb(24 - len(y), 6 - k) / comb(24, 6) for k in errors])
    mass = prior * likelihood
    return mass.sum(), mass @ (states > 0) / mass.sum()


class ProbeValueTest(unittest.TestCase):
    def test_all_patterns_against_full_posterior(self):
        h = np.array([1, -1, -1, 1, 1, -1, 1, -1])
        a = np.array([7, 4, 2])
        for rates in ((0.9, 0.7, 0.5), (0.7,), (1.0,), (0.5,)):
            for y in product((-1, 1), repeat=2):
                with self.subTest(rates=rates, y=y):
                    mass, prior = enumerate_worlds(h, a, y, rates)
                    p, gain = expected(h, a, y, rates)
                    np.testing.assert_allclose(p, prior, atol=1e-14, rtol=0)
                    self.assertEqual(np.shape(gain), ())
                    self.assertGreaterEqual(gain, 0)
                    joint = 0
                    for sign in (-1, 1):
                        full = (*y, sign)
                        branch, result = enumerate_worlds(h, a, full, rates)
                        prob = posterior(h, a, full, rates)
                        np.testing.assert_allclose(prob, result, atol=1e-14, rtol=0)
                        joint += branch * np.maximum(prob, 1 - prob).sum()
                    self.assertAlmostEqual(
                        gain, joint / mass - np.maximum(p, 1 - p).sum(), places=12
                    )

    def test_half_rate_unknown_sources_stay_fair(self):
        a = np.array([6, 3, 4])
        h = np.ones(8)
        p, gain = expected(h, a, [1, -1], (0.5,))
        want = np.full(8, 0.5)
        want[a[:2]] = [0.75, 0.25]
        np.testing.assert_array_equal(p, want)
        self.assertEqual(gain, 0.25)
        want[a[2]] = 0.25
        np.testing.assert_array_equal(posterior(h, a, [1, -1, -1], (0.5,)), want)

    def test_no_unseen_reply_or_cross_group_leakage(self):
        rng = np.random.default_rng(87)
        h = rng.choice([-1, 1], (3, 4, 8))
        y = rng.choice([-1, 1], (3, 4, 3))
        a = np.array([[1, 0, 3], [2, 5, 6], [0, 6, 3], [4, 1, 0]])
        rates = (0.9, 0.7, 0.5)
        p, gain = expected(h, a, y[..., :2], rates)
        self.assertEqual(p.shape, (3, 4, 8))
        self.assertEqual(gain.shape, (3, 4))
        with self.assertRaises(ValueError):
            expected(h, a, y, rates)
        y[..., -1] *= -1
        a[:, -1] = 7
        h[0] *= -1
        y[0] *= -1
        after, again = expected(h, a, y[..., :2], rates)
        np.testing.assert_array_equal(again, gain)
        np.testing.assert_array_equal(after[1:], p[1:])
        np.testing.assert_allclose(after[0], 1 - p[0])
        result = posterior(h, a, y, rates)
        for i, j in np.ndindex(3, 4):
            np.testing.assert_array_equal(
                result[i, j], posterior(h[i, j], a[j], y[i, j], rates)
            )

    def test_invalid_observations(self):
        for h, a, y, rates in [
            ([1] * 8, [2, 2, 3], [1, 1], (0.9,)),
            ([1] * 8, [2, 6, 8], [1, 1], (0.9,)),
            ([0] * 8, [2, 6, 3], [1, 1], (0.9,)),
            ([1] * 8, [2, 6, 3], [1, 0], (0.9,)),
            ([1] * 8, [2, 6, 3], [1, 1], ()),
            ([1] * 8, [2, 6, 3], [1, 1], (1.2,)),
        ]:
            with self.assertRaises(ValueError):
                expected(h, a, y, rates)
