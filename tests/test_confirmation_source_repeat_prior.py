"""Synthetic checks for the R5653 mixture histogram and posterior."""

import unittest
from itertools import product
from math import comb, exp, log

import numpy as np
import rtm_carry_online_budget_confirmation_source_repeat_prior as m


def reference(hist, fitted):
    """Enumerate the 1,887 priors using scalar probabilities at occupied bins."""
    n = len(hist) - 1
    rows, values = [], []
    occupied = np.flatnonzero(hist)
    for i, j, width in product(range(2, 39), range(-8, 9), (3, 4, 5)):
        u = i / 40
        center = sum(fitted) / 2 + j / 200
        half = (fitted[1] - fitted[0]) * width / 8
        low, high = center - half, center + half
        score = 0
        for k in occupied:
            a = low ** int(k) * (1 - low) ** int(n - k)
            b = high ** int(k) * (1 - high) ** int(n - k)
            score += int(hist[k]) * log(comb(n, k) * ((1 - u) * a + u * b))
        rows.append([u, low, high])
        values.append(score)
    maximum = max(values)
    return np.average(rows, axis=0, weights=[exp(s - maximum) for s in values])


class RepeatPrior(unittest.TestCase):
    def test_histogram_seed_and_mixture_law(self):
        for n in (64, 256):
            pmf = np.array(
                [
                    comb(n, k)
                    * (
                        0.75 * 0.125**k * 0.875 ** (n - k)
                        + 0.25 * 0.625**k * 0.375 ** (n - k)
                    )
                    for k in range(n + 1)
                ]
            )
            rng = np.random.default_rng([5653, 2, 3, 1, 63, n])
            expected = rng.multinomial(32768 // n, pmf)
            got = m.sample(0.25, [0.125, 0.625], 2, 3, 1, 63, n)
            self.assertEqual(got.dtype, np.int64)
            self.assertEqual(got.shape, (n + 1,))
            self.assertEqual(got.sum() * n, 32768)
            np.testing.assert_array_equal(got, expected)

    def test_one_class_is_shared_by_all_confirmations_in_a_history(self):
        # With deterministic component rates, only the two endpoints can occur.
        hist = m.sample(0.5, [0, 1], 1, 1, 2, 7, 64)
        self.assertEqual(hist[1:-1].sum(), 0)
        self.assertTrue(hist[0] > 0 and hist[-1] > 0)

    def test_posterior_matches_independent_scalar_enumeration(self):
        fitted = [0.25, 0.625]
        for n in (64, 256):
            hist = np.zeros(n + 1, dtype=np.int64)
            hist[[0, n // 4, n // 2, 5 * n // 8, n]] = [1, 5, 1, 3, 1]
            expected = reference(hist, fitted)
            result = m.estimate(hist, fitted)
            self.assertEqual(result.shape, (3,))
            np.testing.assert_allclose(result, expected, atol=1e-12, rtol=0)

    def test_batched_reversal_symmetry_and_chunking(self):
        rng = np.random.default_rng(77)
        hist = rng.integers(0, 3, size=(2, 65, 65))
        result = m.estimate(hist, [0.25, 0.5])
        self.assertEqual(result.shape, (2, 65, 3))
        reverse = m.estimate(hist[..., ::-1], [0.5, 0.75])
        np.testing.assert_allclose(
            reverse, 1 - result[..., [0, 2, 1]], atol=1e-12, rtol=0
        )
        for i in (0, 127, 128, 129):
            row = hist.reshape(-1, 65)[i]
            expected = m.estimate(row, [0.25, 0.5])
            np.testing.assert_allclose(
                result.reshape(-1, 3)[i], expected, atol=1e-12, rtol=0
            )

    def test_extreme_histograms_stay_finite(self):
        hist = np.zeros((2, 257), dtype=np.int64)
        hist[0, -1] = 128
        hist[1, 0] = 128
        result = m.estimate(hist, [0.041, 0.043])
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue((result[:, 1] < result[:, 2]).all())
        self.assertTrue((result[0] > result[1]).all())

    def test_invalid_indices_histograms_and_rates(self):
        for args in (
            (3, 0, 0, 0, 64),
            (0, 4, 0, 0, 64),
            (0, 0, -1, 0, 64),
            (0, 0, 0, 64, 64),
            (0, 0, 0, 0, 128),
        ):
            with self.assertRaises(ValueError):
                m.sample(0.75, [0.1, 0.2], *args)
        hist = np.ones(65, int)
        for bad in (hist[:-1], hist * 0, -hist, hist / 2, np.stack((hist, hist * 0))):
            with self.assertRaises(ValueError):
                m.estimate(bad, [0.2, 0.3])
        for q in ([0.4, 0.2], [0.1, 0.1], [0.01, 0.2], [0.8, 0.99], [0.4, np.nan]):
            with self.assertRaises(ValueError):
                m.estimate(hist, q)
