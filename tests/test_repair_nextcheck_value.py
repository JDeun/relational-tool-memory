"""Synthetic enumeration of possible replies, latent rates and future signs."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_nextcheck_value import Bank, gains


def brute(grid, weights, restart, rho, a, b):
    """Update the entire discrete posterior, without using its variance."""

    def risks(prob):
        loss = np.mean(prob * (1 - prob))
        reward = []
        for left, right in zip(a, b, strict=True):
            for s, t in product((-1, 1), repeat=2):
                evidence = s * left * (1 - 2 * prob[0]) - t * right * (1 - 2 * prob[1])
                reward.append(0.61375 + 0.21375 * abs(evidence))
        return np.array([loss, np.mean(reward)])

    prior = restart @ grid
    baseline = risks(rho * (weights @ grid) + (1 - rho) * prior)
    result = []
    for source in (0, 1):
        avg = np.zeros(2)
        for likelihood in (grid, 1 - grid):
            posterior = weights.copy()
            posterior[source] *= likelihood
            probability = posterior[source].sum()
            if probability:
                posterior[source] /= probability
                avg += probability * risks(rho * (posterior @ grid) + (1 - rho) * prior)
        result.append([baseline[0] - avg[0], avg[1] - baseline[1]])
    return np.array(result).T


class NextCheckTest(unittest.TestCase):
    def test_sorted_bank_matches_all_maxima(self):
        rng = np.random.default_rng(103)
        a = np.r_[0, 0, 1, 1, 2, 4, rng.random(300)]
        b = np.r_[0, 1, 0, 1, 2, 4, rng.random(300)]
        mean = rng.random((5, 8, 2))
        mean[0, :5] = [[0, 0], [1, 1], [0, 0.5], [0.5, 1], [0.5, 0.5]]
        x, y = np.moveaxis(abs(1 - 2 * mean), -1, 0)
        expected = np.maximum(x[..., None] * a, y[..., None] * b).mean(-1)
        bank = Bank(a, b)
        a[:] = b[:] = 0
        value = bank.value(mean.astype(float))
        self.assertEqual(value.dtype, np.float64)
        np.testing.assert_allclose(value, expected, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(
            bank.value(1 - mean), expected, rtol=1e-14, atol=1e-15
        )
        self.assertEqual(bank.value([0.5, 0.5]), 0)
        self.assertEqual(Bank([0], [5]).value([0, 1]), 5)
        self.assertEqual(Bank([3], [0]).value([1, 0.5]), 3)
        self.assertEqual(Bank([0], [0]).value([1, 0.5]), 0)

    def test_enumeration_and_source_exchange(self):
        rng = np.random.default_rng(1031)
        grid = np.array([0, 0.25, 0.5, 0.875, 1])
        weights = rng.dirichlet(np.ones(5), size=(3, 4, 2))
        weights[0, 0] = np.eye(5)[[0, 4]]
        weights[0, 1] = [[0.5, 0, 0, 0, 0.5], [0, 0, 1, 0, 0]]
        prior = np.array([[0.1, 0.2, 0.4, 0.1, 0.2], [0.7, 0.1, 0.1, 0, 0.1]])
        a, b = [0, 0.8, 0.55, 0.7, 0.25], [0.1, 0.5, 0, 0.7, 0.25]
        bank = Bank(a, b)
        m = weights @ grid
        v = (weights * (grid - m[..., None]) ** 2).sum(-1)
        for rho in (0.0, 0.37, 95 / 96, 1.0):
            got = np.stack(gains(m, v, prior @ grid, bank, rho=rho))
            self.assertEqual(got.shape, (2, 3, 4, 2))
            self.assertTrue((got >= 0).all())
            for i, j in np.ndindex(3, 4):
                expected = brute(grid, weights[i, j], prior, rho, a, b)
                np.testing.assert_allclose(got[:, i, j], expected, rtol=0, atol=5e-15)
            reverse = gains(
                m[..., ::-1], v[..., ::-1], (prior @ grid)[::-1], Bank(b, a), rho=rho
            )
            np.testing.assert_allclose(
                np.stack(reverse)[..., ::-1], got, rtol=0, atol=5e-15
            )

    def test_distinct_optima_and_deterministic_sources(self):
        m = [0.5, 0.5]
        bank = Bank([0], [1])
        brier, reward = gains(m, [0.25, 0.125], 0.5, bank, rho=1)
        np.testing.assert_allclose(brier, [0.125, 0.03125], atol=1e-15, rtol=0)
        np.testing.assert_allclose(reward, [0, 0.106875], atol=1e-15, rtol=0)
        for mean in ([0, 1], [0.2, 0.5]):
            got = gains(mean, [0, 0], 0.8, bank)
            np.testing.assert_array_equal(got, np.zeros((2, 2)))
        np.testing.assert_array_equal(
            gains(m, [0.25, 0.25], 0.5, bank, rho=0), np.zeros((2, 2))
        )
        np.testing.assert_allclose(
            gains(m, [0.25, 0.25], 0.5, bank)[0], 0.125 * (95 / 96) ** 2
        )

    def test_invalid_input(self):
        for a, b in (
            ([], []),
            ([1], [1, 2]),
            ([1], [-1]),
            ([np.nan], [0]),
            ([[1]], [[1]]),
        ):
            self.assertRaises(ValueError, Bank, a, b)
        bank = Bank([1], [1])
        for m in ([1], 1, [-0.1, 1], [1, 1.1], [0, np.inf]):
            self.assertRaises(ValueError, bank.value, m)
        for v in ([0.2], [0.26, 0], [-0.01, 0], [0, np.nan]):
            self.assertRaises(ValueError, gains, [0.5, 0.5], v, 0, bank)
        for rho in (-0.1, 1.1, np.nan, [0.5]):
            self.assertRaises(ValueError, gains, [0, 0], [0, 0], 0.2, bank, rho=rho)
        for prior in ([0, 0, 0], -1, [0, np.inf]):
            self.assertRaises(ValueError, gains, [0, 0], [0, 0], prior, bank)
