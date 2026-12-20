"""Synthetic checks for the R5639 coherence moment."""

import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_coherence as m


def distributions(low, high):
    """Independent Bernoulli convolution at each fixed number of high positions."""
    rows = []
    for h in range(17):
        row = np.ones(1)
        for p in [low] * (16 - h) + [high] * h:
            row = np.convolve(row, [1 - p, p])
        rows.append(row)
    return np.stack(rows)


class Coherence(unittest.TestCase):
    def test_all_fixed_class_compositions(self):
        for rates in ((0.125, 0.625), (0.13, 0.27), (0, 1)):
            laws = distributions(*rates)
            result = m.estimate(laws, np.arange(17), rates)
            self.assertEqual(result.shape, (17, 3))
            signed_sum = 2 * np.arange(17) - 16
            pair = (rates[1] - rates[0]) ** 2 * (signed_sum**2 - 16) / 4
            np.testing.assert_allclose(result[:, 0], pair, rtol=0, atol=2e-14)
            for col in (1, 2):
                np.testing.assert_allclose(
                    result[:, col], (signed_sum / 16) ** 2, rtol=0, atol=2e-14
                )

    def test_homogeneous_and_mixed_environments(self):
        rates = [0.21, 0.39]
        laws = distributions(*rates)
        homogeneous = (laws[0] + laws[16]) / 2
        mixture = 2 / 3 * homogeneous + 1 / 3 * laws[8]
        # Pool the histories before clipping. Both environments have the
        # same expected number of mismatches but different pair moments.
        self.assertAlmostEqual((homogeneous - mixture) @ np.arange(17), 0)
        result = m.estimate([homogeneous, mixture], np.arange(17), rates)
        np.testing.assert_allclose(result[:, 1], [1, 2 / 3], rtol=0, atol=1e-14)
        np.testing.assert_allclose(result[:, 2], [1, 2 / 3], rtol=0, atol=1e-14)

    def test_weighted_histories_match_expanded_ordered_pairs(self):
        t = np.array([2, 8, 2, 0, 14], dtype=np.uint8)
        counts = np.random.default_rng(17).integers(0, 8, (3, 2, len(t)))
        result = m.estimate(counts, t, [0.2, 0.6])
        self.assertEqual(result.shape, (3, 2, 3))
        for i, j in np.ndindex(counts.shape[:-1]):
            observed = np.repeat(t, counts[i, j])
            bits = (np.arange(16) < observed[:, None]) - 0.4
            products = bits[:, :, None] * bits[:, None, :]
            moment = products[:, ~np.eye(16, dtype=bool)].sum(1).mean()
            self.assertAlmostEqual(result[i, j, 0], moment)
            np.testing.assert_allclose(
                m.estimate(10 * counts[i, j], t, [0.2, 0.6]), result[i, j]
            )

    def test_clip_and_nonpositive_gap(self):
        t = [0, 8, 16]
        result = m.estimate(np.eye(3), t, [0.25, 0.75])
        np.testing.assert_array_equal(result[:, 0], [60, -4, 60])
        np.testing.assert_array_equal(result[:, 1], [3.8125, -0.1875, 3.8125])
        np.testing.assert_array_equal(result[:, 2], [1, 0, 1])
        for rates in ([0.5, 0.5], [0.75, 0.25]):
            got = m.estimate(np.eye(3), t, rates)
            np.testing.assert_array_equal(got[:, 0], result[:, 0])
            np.testing.assert_array_equal(got[:, 1:], 0)

    def test_reject_invalid_rows_weights_and_rates(self):
        for counts in ([0, 0], [1, -1], [0, np.nan], [1, np.inf], [[1, 1], [0, 0]], 1):
            with self.assertRaises(ValueError):
                m.estimate(counts, [0, 1], [0.2, 0.3])
        for t in ([0], [0, 17], [1.5, 3], [2, -1], [0, np.nan], [[0, 1]]):
            with self.assertRaises(ValueError):
                m.estimate([1, 2], t, [0.2, 0.3])
        for rates in ([0.2], [0.2, 1.1], [0.2, np.nan], [-0.1, 0.5]):
            with self.assertRaises(ValueError):
                m.estimate([1, 2], [0, 1], rates)
