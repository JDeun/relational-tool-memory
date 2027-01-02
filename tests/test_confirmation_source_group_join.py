"""Synthetic checks of R5654 conditional matching and per-history uncertainty."""

import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_group_join as m


class GroupJoin(unittest.TestCase):
    def setUp(self):
        self.law = np.zeros((2673, 3, 2))
        self.law[2, 0, 0] = 0.125
        self.law[7, 1, 0] = 0.25
        self.law[13, 1, 1] = 0.25
        self.law[18, 2, 1] = 0.375
        self.hist = np.zeros(257, dtype=np.int64)
        self.hist[[0, 32, 37, 39, 40, 44, 51, 256]] = 16

    def test_conditional_class_and_row_draw_order(self):
        q = np.array([0.125, 0.1875])
        result = m.pair(self.hist, self.law, q, 1, 2, 3, 57)
        self.assertEqual(result.shape, (128, 2))
        self.assertEqual(result.dtype, np.int64)
        k = np.repeat(np.arange(257), self.hist)
        # Direct probabilities are representable at these particular rates.
        likelihood = q ** k[:, None] * (1 - q) ** (256 - k[:, None])
        model = likelihood * [0.375, 0.625]
        rng = np.random.default_rng([5654, 1, 2, 3, 57])
        high = rng.random(128) < model[:, 1] / model.sum(1)
        rows = np.empty(128, dtype=int)
        rows[~high] = rng.choice([2, 7], size=(~high).sum(), p=[1 / 3, 2 / 3])
        rows[high] = rng.choice([13, 18], size=high.sum(), p=[0.4, 0.6])
        np.testing.assert_array_equal(result, np.column_stack((rows, k)))
        np.testing.assert_array_equal(
            np.bincount(result[:, 1], minlength=257), self.hist
        )

    def test_log_space_and_degenerate_priors(self):
        hist = np.zeros(257, int)
        hist[256] = 128
        result = m.pair(hist, self.law, [1e-4, 2e-4], 0, 0, 0, 0)
        self.assertTrue(np.isin(result[:, 0], [13, 18]).all())
        for y in (0, 1):
            law = np.zeros_like(self.law)
            law[300 + y, 0, y] = 1
            test = m.pair(self.hist, law, [0.1, 0.2], 2, 3, 3, 63)
            np.testing.assert_array_equal(test[:, 0], 300 + y)
        with self.assertRaises(ValueError):
            m.pair(self.hist, self.law, [0, 1], 0, 0, 0, 0)

    def test_strength_against_explicit_history_level_calculation(self):
        rng = np.random.default_rng(9)
        pairs = rng.integers([2673, 257], size=(64, 128, 2))
        recent = rng.random(2673)
        candidates = rng.random((7, 2673))
        params = rng.uniform([0.08, 0.12, 0.26], [0.8, 0.19, 0.33], size=(64, 3))
        result = m.strength(pairs, recent, candidates, params)
        self.assertEqual(result.shape, (64, 7, 4))
        for i in (0, 1, 32, 63):
            prior, low, high = params[i]
            row, count = pairs[i].T
            # Independent odds-based prevalence correction.
            odds = np.vstack((recent, candidates))[:, row]
            odds = odds / (1 - odds) * (prior / (1 - prior))
            p = odds / (1 + odds)
            for j, candidate in enumerate(p[1:]):
                d = candidate - p[0]
                h = d * ((count / 256 - low) / (high - low) - p[0])
                a = np.mean(d**2)
                b = np.mean(h)
                se = np.sqrt(np.sum((h - b) ** 2) / (128 * 127))
                expected = [a, b, se, np.clip((b - 1.645 * se) / a, 0, 1)]
                np.testing.assert_allclose(result[i, j], expected, atol=1e-14, rtol=0)

    def test_zero_movement_and_clipping(self):
        pairs = np.zeros((1, 128, 2), int)
        pairs[..., 1] = 192
        recent = np.full(2673, 0.5)
        candidates = np.stack([recent, recent + 0.25, recent - 0.25])
        result = m.strength(pairs, recent, candidates, [[0.5, 0.25, 0.75]])
        np.testing.assert_array_equal(result[0, 0], 0)
        np.testing.assert_array_equal(result[0, 1], [0.0625, 0.125, 0, 1])
        np.testing.assert_array_equal(result[0, 2], [0.0625, -0.125, 0, 0])

    def test_invalid_histogram_law_and_observation_axes(self):
        for hist in (self.hist[:-1], self.hist * 2, self.hist.astype(float)):
            with self.assertRaises(ValueError):
                m.pair(hist, self.law, [0.1, 0.2], 0, 0, 0, 0)
        for law in (self.law[:, :2], self.law * 2):
            with self.assertRaises(ValueError):
                m.pair(self.hist, law, [0.1, 0.2], 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            m.pair(self.hist, self.law, [0.1, 0.2], 0, 0, 0, 64)
        recent = np.full(2673, 0.5)
        pairs = np.zeros((1, 128, 2), int)
        params = [[0.5, 0.2, 0.3]]
        for bad, rates in (
            (pairs[:, :-1], params),
            (pairs + [2673, 0], params),
            (pairs + [0, 257], params),
            (pairs, [[0.5, 0.2, 0.2]]),
            (pairs, [[0.5, 0.3, 0.2]]),
        ):
            with self.assertRaises(ValueError):
                m.strength(bad, recent, recent[None], rates)
