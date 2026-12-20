"""Synthetic checks of the R5650 centered calibration formula."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_centered as m
import rtm_carry_online_budget_confirmation_source_switch_fit as old


class CenteredCalibration(unittest.TestCase):
    def test_pseudo_values_against_expanded_observations(self):
        rng = np.random.default_rng(50)
        draws = rng.integers(0, 9, size=(3, 2, 7, 2))
        recent = rng.random(7)
        candidates = rng.random((4, 7))
        rates = np.array([0.15625, 0.3125])
        result = m.estimate(draws, recent, candidates, rates)
        self.assertEqual(m.FIELDS, old.FIELDS)
        self.assertEqual(result.shape, (3, 2, 4, 5))
        for i, j in np.ndindex(draws.shape[:2]):
            x, z = np.repeat(
                np.indices((7, 2)).reshape(2, -1), draws[i, j].ravel(), axis=1
            )
            n = len(z)
            for k, candidate in enumerate(candidates):
                d = candidate[x] - recent[x]
                cov = np.cov(d, z)[0, 1] / (rates[1] - rates[0])
                a = (d**2).mean()
                b = cov + (d * (0.5 - recent[x])).mean()
                h = (
                    n
                    / (n - 1)
                    * (d - d.mean())
                    * (z - z.mean())
                    / (rates[1] - rates[0])
                )
                h += d * (0.5 - recent[x])
                se = h.std(ddof=1) / np.sqrt(n)
                self.assertAlmostEqual(h.mean(), b)
                expected = [
                    a,
                    b,
                    se,
                    np.clip((b - 1.645 * se) / a, 0, 1),
                    np.clip(b / a, 0, 1),
                ]
                np.testing.assert_allclose(
                    result[i, j, k], expected, rtol=0, atol=1e-13
                )

    def test_midpoint_invariance_and_cancellation_in_expectation(self):
        # Balanced Y. Enumerate every possible i.i.d. pair of (history,bit)
        # outcomes. The fitted gap is correct but the midpoint is too low.
        truth = np.array([0.75, 0.25])
        actual = np.array([0.25, 0.75])
        fitted = actual - 0.125
        bit_probability = actual[0] + (actual[1] - actual[0]) * truth
        law = np.column_stack([1 - bit_probability, bit_probability]).ravel() / 2
        pairs = list(product(range(4), repeat=2))
        weights = np.array([law[i] * law[j] for i, j in pairs])
        draws = np.array([np.bincount(pair, minlength=4) for pair in pairs]).reshape(
            -1, 2, 2
        )
        recent = np.array([0.125, 0.625])
        candidate = np.array([[0.875, 0.375]])
        result = m.estimate(draws, recent, candidate, fitted)
        np.testing.assert_array_equal(
            result, m.estimate(draws, recent, candidate, actual)
        )
        d = candidate[0] - recent
        target = np.mean(d * (truth - recent))
        self.assertAlmostEqual(weights @ result[:, 0, 1], target)
        legacy = old.estimate(draws, recent, candidate, fitted)
        self.assertAlmostEqual(
            weights @ legacy[:, 0, 1] - target, 0.125 * d.mean() / 0.5
        )

    def test_zero_signal_invalid_gap_and_clipping(self):
        args = ([[0, 2], [0, 0]], [0.25, 0.5], [[0.25, 0.1], [0.5, 0.9], [0, 0]])
        with np.errstate(divide="raise", invalid="raise"):
            values = m.estimate(*args, [0.25, 0.75])
            np.testing.assert_array_equal(values[0], 0)
            np.testing.assert_array_equal(values[1], [0.0625, 0.0625, 0, 1, 1])
            np.testing.assert_array_equal(values[2], [0.0625, -0.0625, 0, 0, 0])
            for rates in ([0.25, 0.25], [0.75, 0.25]):
                disabled = m.estimate(*args, rates)
                np.testing.assert_array_equal(disabled[:, 0], values[:, 0])
                np.testing.assert_array_equal(disabled[:, 1:], 0)

    def test_multiple_memory_blocks_match_individual_draws(self):
        rng = np.random.default_rng(13)
        draws = rng.integers(0, 10, size=(65, 4096, 2))
        args = (rng.random(4096), rng.random((2, 4096)), [0.15, 0.32])
        results = m.estimate(draws, *args)
        for i in (0, 63, 64):
            np.testing.assert_allclose(
                results[i], m.estimate(draws[i], *args), atol=1e-13, rtol=0
            )

    def test_invalid_frequencies_and_inputs(self):
        for counts in (
            [[0, 0]],
            [[1, 0]],
            [[-1, 4]],
            [[0.5, 1.5]],
            [[2]],
            [[[1, 1]], [[0, 1]]],
        ):
            with self.assertRaises(ValueError):
                m.estimate(counts, [0.2], [[0.7]], [0.1, 0.4])
        for r, c, q in (
            ([0.2], [0.3], [0.1, 0.4]),
            ([0.2], [[0.5, 0.6]], [0.1, 0.4]),
            ([0.2], [[np.nan]], [0.1, 0.4]),
            ([1.2], [[0.8]], [0.1, 0.4]),
            ([0.2], [[0.6]], [0.1]),
            ([0.2], [[0.6]], [0.1, -0.5]),
        ):
            with self.assertRaises(ValueError):
                m.estimate([[2, 2]], r, c, q)
