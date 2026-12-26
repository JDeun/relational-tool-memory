"""Synthetic checks for R5649, without model predictions or trial data."""

import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_switch_fit as m


class SwitchFit(unittest.TestCase):
    def test_draw_axes_against_individual_observations(self):
        rng = np.random.default_rng(49)
        draws = rng.integers(0, 6, size=(2, 3, 7, 2))
        recent = rng.random(7)
        candidates = rng.random((4, 7))
        fitted = np.array([0.14, 0.29])
        actual = m.estimate(draws, recent, candidates, fitted)
        self.assertEqual(actual.shape, (2, 3, 4, 5))
        for i, j in np.ndindex(draws.shape[:2]):
            x, z = np.repeat(
                np.indices((7, 2)).reshape(2, -1), draws[i, j].ravel(), axis=1
            )
            y = (z - fitted[0]) / (fitted[1] - fitted[0])
            for k, p in enumerate(candidates):
                d = p[x] - recent[x]
                b = d * (y - recent[x])
                a = np.mean(d**2)
                se = b.std(ddof=1) / np.sqrt(len(b))
                expected = [
                    a,
                    b.mean(),
                    se,
                    np.clip((b.mean() - 1.645 * se) / a, 0, 1),
                    np.clip(b.mean() / a, 0, 1),
                ]
                np.testing.assert_allclose(
                    actual[i, j, k], expected, rtol=0, atol=1e-14
                )

    def test_correct_rates_recover_clean_label_brier_moments(self):
        clean = np.array([[4, 12], [20, 4], [4, 4]])
        q = np.array([0.25, 0.75])
        draws = (clean @ np.column_stack((1 - q, q))).astype(int)
        recent = np.array([0.6, 0.4, 0.55])
        cand = np.array([[0.9, 0.1, 0.8], [0.1, 0.9, 0.2]])
        stats = m.estimate(draws, recent, cand, q)
        self.assertEqual(stats.shape, (2, 5))
        for p, (a, b, _, guarded, unguarded) in zip(cand, stats, strict=True):
            d = (p - recent)[:, None]
            y = np.arange(2) - recent[:, None]
            self.assertAlmostEqual(a, (clean * d**2).sum() / clean.sum())
            self.assertAlmostEqual(b, (clean * d * y).sum() / clean.sum())
            self.assertLessEqual(guarded, unguarded)
            for strength in (0, guarded, unguarded, 1):
                gain = (clean * (y**2 - (y - strength * d) ** 2)).sum() / clean.sum()
                self.assertAlmostEqual(gain, 2 * strength * b - strength**2 * a)

    def test_sample_size_controls_guard_but_not_unguarded_strength(self):
        draws = np.array([[[1, 3]], [[100, 300]]])
        result = m.estimate(draws, [0.5], [[1]], [0, 1])[:, 0]
        np.testing.assert_allclose(result[0], [0.25, 0.125, 0.125, 0, 0.5])
        se = np.sqrt((0.0625 - 0.125**2) / 399)
        self.assertAlmostEqual(result[1, 2], se)
        self.assertAlmostEqual(result[1, 3], (0.125 - 1.645 * se) / 0.25)
        self.assertEqual(result[1, 4], 0.5)

    def test_zero_denominator_invalid_gap_and_clipping(self):
        args = ([[0, 2], [0, 0]], [0.5, 0.2], [[0.5, 0.9], [0.75, 0.1], [0.25, 0.5]])
        with np.errstate(divide="raise", invalid="raise"):
            valid = m.estimate(*args, [0.25, 0.75])
            np.testing.assert_array_equal(valid[0], 0)
            np.testing.assert_array_equal(valid[1], [0.0625, 0.25, 0, 1, 1])
            np.testing.assert_array_equal(valid[2], [0.0625, -0.25, 0, 0, 0])
            for fitted in ([0.25, 0.25], [0.75, 0.25]):
                bad = m.estimate(*args, fitted)
                np.testing.assert_array_equal(bad[:, 0], valid[:, 0])
                np.testing.assert_array_equal(bad[:, 1:], 0)

    def test_validation(self):
        for draws in ([[0, 1]], [[-1, 3]], [[1.5, 2.5]], [[2]], [[[1, 1]], [[0, 0]]]):
            with self.assertRaises(ValueError):
                m.estimate(draws, [0.5], [[0.7]], [0.1, 0.3])
        for recent, candidates, fitted in (
            ([0.5], [[0.5, 0.9]], [0.2, 0.3]),
            ([0.5], [0.5], [0.2, 0.3]),
            ([0.5], [[np.nan]], [0.2, 0.3]),
            ([1.1], [[0.5]], [0.2, 0.3]),
            ([0.5], [[0.5]], [0.2]),
            ([0.5], [[0.5]], [0.2, -0.3]),
        ):
            with self.assertRaises(ValueError):
                m.estimate([[2, 1]], recent, candidates, fitted)
