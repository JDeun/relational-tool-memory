"""Exact independent likelihoods and leave-one-source-out timing."""

import unittest

import numpy as np
import rtm_notice_direction as trial


class DirectionChecks(unittest.TestCase):
    def test_independent(self):
        rng = np.random.default_rng(80801)
        early = rng.random((16, 8, 4, 8))
        final = rng.random(early.shape[:3])
        high = np.tile([0.15, 0.85, 0.15, 0.85], (16, 1))
        pred = trial.estimate(early, final, high)
        odds = np.ones((16, 4))
        for i in range(8):
            expected = (0.15 + 0.85 * odds) / (1 + odds)
            for t in range(8):
                np.testing.assert_allclose(pred["independent"][:, i, :, t], expected, rtol=0, atol=1e-12)
            factor = 0.15 + 0.7 * final[:, i]
            odds *= factor / (1 - factor)
        second = trial.estimate(early, final, 1 - high)
        for k in pred:
            np.testing.assert_allclose(pred[k], second[k], rtol=0, atol=1e-12)

    def test_own_observation(self):
        rng = np.random.default_rng(80802)
        early = rng.random((8, 8, 4, 8))
        final = rng.random(early.shape[:3])
        high = np.tile([0.85, 0.15, 0.15, 0.85], (8, 1))
        initial = trial.estimate(early, final, high)
        early[:, :, 1, :] = 0
        final[:, 5:] = 0.5
        after = trial.estimate(early, final, high)
        for k in initial:
            np.testing.assert_array_equal(initial[k][:, :6, 1], after[k][:, :6, 1])


if __name__ == "__main__":
    unittest.main()
