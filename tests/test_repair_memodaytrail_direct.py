"""Synthetic checks for the daily reliability filter and group-local decisions."""

import unittest
from math import comb, factorial, prod

import numpy as np
from rtm_repair_memodayprobevalue_direct import posterior as fixed_posterior
from rtm_repair_memodaytrail_direct import filter_prior, likelihood, posterior


def _binomial(n, p):
    return np.array([comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])


def _by_error_histogram(p):
    """Condition on multiplicities of groups with zero through three errors."""
    out = np.zeros(9)
    for triples in range(3):
        for doubles in range((6 - 3 * triples) // 2 + 1):
            singles = 6 - 3 * triples - 2 * doubles
            clean = 8 - singles - doubles - triples
            layouts = factorial(8) // prod(
                factorial(k) for k in (clean, singles, doubles, triples)
            )
            mixed = singles + doubles
            prob = layouts * 3**mixed / comb(24, 6)
            # Mixed masks require one minority receipt in a specified position.
            out += prob * np.convolve(
                _binomial(8 - mixed, p**3 + (1 - p) ** 3),
                _binomial(mixed, p * (1 - p)),
            )
    return out


class TrailDirectTest(unittest.TestCase):
    def test_likelihood_known_and_histogram(self):
        table = likelihood()
        self.assertEqual(table.dtype, np.float64)
        self.assertEqual(table.shape, (3, 9))
        np.testing.assert_allclose(table.sum(axis=1), 1, rtol=1e-15)
        np.testing.assert_array_equal(table[2], _binomial(8, 0.25))
        for row, rate in zip(table, (0.9, 0.7, 0.5), strict=True):
            np.testing.assert_allclose(row, _by_error_histogram(rate), rtol=1e-14)

    def test_previous_days_only(self):
        counts = np.array([[8, 0, 2, 6], [8, 0, 7, 0]])
        p = filter_prior(counts)
        self.assertEqual(p.shape, (2, 4, 3))
        np.testing.assert_array_equal(p[0, :3], p[1, :3])
        self.assertFalse(np.allclose(p[0, 3], p[1, 3]))
        transition = np.full((3, 3), 0.03)
        np.fill_diagonal(transition, 0.94)
        for row in range(2):
            prob = np.full(3, 1 / 3)
            for day, k in enumerate(counts[row]):
                np.testing.assert_allclose(p[row, day], prob, rtol=1e-14)
                prob *= likelihood()[:, k]
                prob = (prob / prob.sum()) @ transition
        np.testing.assert_array_equal(p[0], filter_prior(counts[0]))
        self.assertEqual(filter_prior(np.empty(0, dtype=int)).shape, (0, 3))
        long = filter_prior(np.tile([0, 8], 1024))
        self.assertTrue(np.all((long >= 0.03) & (long <= 0.94)))
        np.testing.assert_allclose(long.sum(-1), 1, rtol=1e-15)

    def test_mixture_prior_and_local_information(self):
        rng = np.random.default_rng(93)
        h = rng.choice([-1, 1], size=(2, 5, 8, 8))
        a = rng.permuted(np.broadcast_to(np.arange(8), (5, 8, 8)), axis=-1)[..., :3]
        y = rng.choice([-1, 1], size=(2, 5, 8, 3))
        prior = np.array([[[0.25, 0.5, 0.25]], [[0, 0, 1]]])
        p = posterior(h, a, y, prior)
        self.assertEqual(p.dtype, np.float64)
        for i, rates in enumerate(((0.9, 0.7, 0.7, 0.5), (0.5,))):
            ref = fixed_posterior(h[i], a, y[i], rates)
            np.testing.assert_allclose(p[i], ref, atol=1e-14, rtol=0)
        y[..., 0, :] *= -1
        other = posterior(h, a, y, prior)
        np.testing.assert_array_equal(other[..., 1:, :], p[..., 1:, :])
        self.assertTrue(np.any(other[..., 0, :] != p[..., 0, :]))

    def test_known_rate_and_receipt_inversion(self):
        h = np.ones((8, 8))
        a = np.tile([1, 3, 5], (8, 1))
        y = np.tile([1, 1, -1], (8, 1))
        expected = np.full((8, 8), 0.5)
        expected[:, [1, 3, 5]] = [0.75, 0.75, 0.25]
        np.testing.assert_array_equal(posterior(h, a, y, [0, 0, 1]), expected)
        prob = [0.3, 0.6, 0.1]
        p = posterior(h, a, y, prob)
        np.testing.assert_allclose(posterior(-h, a, -y, prob), 1 - p)

    def test_reject_invalid(self):
        for counts in ([9], [-1], [0.5], 4):
            with self.assertRaises(ValueError):
                filter_prior(counts)
        h = np.ones((8, 8))
        a = np.tile([2, 4, 6], (8, 1))
        y = np.ones((8, 3))
        for prior in ([0, 1, 1], [0.5, -0.5, 1], [np.nan, 0, 1]):
            with self.assertRaises(ValueError):
                posterior(h, a, y, prior)
        with self.assertRaises(ValueError):
            posterior(h, a * 0, y, [1, 0, 0])
        with self.assertRaises(ValueError):
            posterior(h, a, y * 0, [1, 0, 0])
