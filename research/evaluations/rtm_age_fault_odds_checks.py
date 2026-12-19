"""R1093. Validate direction, conditional probabilities and the channel-only update."""

import unittest

import numpy as np
import rtm_age_fault_odds as trial
import torch


class FaultOddsChecks(unittest.TestCase):
    def test_joint_and_odds(self):
        rng = np.random.default_rng(109301)
        original = rng.dirichlet(np.ones(8), size=64).reshape(64, 2, 2, 2)
        original[0] = 0
        original[0, 0, 0, 1] = 1
        x = trial.trial.source.encode(original)
        rows = trial.encode(x[None])
        pair = np.asarray(rows).reshape(64, 2, 4, 2) * 2
        grouped = pair[:, :, [0, 3, 1, 2]].reshape(64, 2, 2, 2, 2)
        permuted = original.transpose(0, 2, 1, 3)
        np.testing.assert_array_equal(grouped[:, 1], permuted)
        np.testing.assert_allclose(
            grouped[:, 0],
            permuted.sum((2, 3), keepdims=True) * permuted.sum(1, keepdims=True),
            rtol=0,
            atol=1e-12,
        )
        z = trial.direct.fit.masses(torch.tensor(rows, dtype=torch.float64))
        s = rng.uniform(-1, 1, size=64)
        weights = original.copy()
        weights[:, :, 1] *= np.exp(16 * s[:, None, None])
        expected = weights[:, :, :, 1].sum((1, 2)) / weights.sum((1, 2, 3))
        np.testing.assert_allclose(
            trial.direct.fit.combine(z, torch.from_numpy(s)),
            expected,
            rtol=0,
            atol=1e-12,
        )

    def test_no_fault(self):
        seq = np.zeros((64, 2, 2, 2))
        seq[:, 0, 0, 1] = 0.3
        seq[:, 1, 0, 0] = 0.7
        original = trial.trial.source.encode(seq)
        reshaped = np.asarray(trial.encode(original[None]))
        np.testing.assert_array_equal(reshaped[..., :8], reshaped[..., 8:])
