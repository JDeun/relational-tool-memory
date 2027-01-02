"""Synthetic checks for a limited diagnostic budget."""

import unittest

import numpy as np
from rtm_repair_memobudgetask_rank import priorities


class TestAskRank(unittest.TestCase):
    def test_uniform_and_grouping(self):
        peak = np.zeros((128, 4, 2))
        probe = np.ones((128, 4), int)
        # The two largest weights share a reply in row zero and differ in row one.
        weights = np.array([[10, 1], [8, 2], [3, 1], [4, 1]])
        peak[:2] = np.log(weights) / 32
        probe[1, [1, 3]] = -1
        result = priorities(peak, probe)
        self.assertEqual(result.shape, (128, 3))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result[0], np.array([2, 5, -2]) / 30)
        np.testing.assert_allclose(result[1], np.array([8, 14, -2]) / 30)
        np.testing.assert_array_equal(result[2:], np.tile([1 / 8, 1 / 2, 0], (126, 1)))

    def test_explicit_posterior_expectation(self):
        rng = np.random.default_rng(124)
        peak = rng.uniform(-0.15, 0.15, size=(128, 4, 2)).astype(np.float32)
        probe = rng.choice([-1.0, 1.0], size=(128, 4))
        probe[:, 3] = probe[:, 1] * probe[:, 2]
        result = priorities(peak, probe)
        for i, row in enumerate(peak):
            prior = np.exp(32 * row.ravel().astype(float))
            prior /= prior.sum()
            answers = np.column_stack((-probe[i], probe[i])).ravel()
            post_success = 0.0
            masses = []
            for y in (-1, 1):
                allowed = prior[answers == y]
                masses.append(allowed.sum())
                post_success += allowed.sum() * (allowed / allowed.sum()).max()
            first, second = sorted(prior, reverse=True)[:2]
            expected = [post_success - first, min(masses), second - first]
            np.testing.assert_allclose(result[i], expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(result, priorities(peak, -probe))

    def test_extreme_peaks_and_top_tie(self):
        peak = np.full((128, 4, 2), -1.0)
        peak[:, 0, :] = 1.0
        result = priorities(peak, np.ones((128, 4)))
        np.testing.assert_allclose(result, np.tile([0.5, 0.5, 0], (128, 1)), atol=1e-15)

    def test_reject_invalid_inputs(self):
        peak = np.zeros((128, 4, 2))
        probe = np.ones((128, 4))
        for p, q in (
            (peak[:-1], probe),
            (peak.astype(int), probe),
            (peak + 1.01, probe),
            (peak - 1.01, probe),
            (peak + np.nan, probe),
            (peak + np.inf, probe),
            (peak, probe[:, :3]),
            (peak, probe * 0),
            (peak, probe * 2),
            (peak, probe.astype(bool)),
            (peak, probe * np.nan),
        ):
            with self.assertRaises(ValueError):
                priorities(p, q)
