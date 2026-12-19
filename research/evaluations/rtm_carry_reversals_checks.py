"""R1644. Validate likelihood weighting and prefix invariance."""

import unittest

import numpy as np
import rtm_carry_reversals as study
import torch


class ReversalChecks(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(len(set(map(tuple, study.INTERVALS))), 37)
        np.testing.assert_array_equal(study.INTERVALS[study.FULL], True)
        for prior in (0.5, 0.8):
            weights = study.posterior(np.full((37, 64), -10000.0), prior)
            np.testing.assert_allclose(weights[0], prior, atol=1e-11, rtol=0)
            np.testing.assert_allclose(weights.sum(0), 1, atol=1e-12, rtol=0)

    def test_likelihood(self):
        # A single permanent rule with independent uniform target and known probe bit.
        steps = np.arange(1, 16, 2)
        base = torch.zeros(1, 16, dtype=torch.float64)
        base[0, :2] = 0.5
        args = (
            np.ones(1),
            np.ones(1),
            [(base, base, 1, 0)] * 16,
            steps,
            np.zeros((15, 2)),
        )
        choices = np.zeros(8, int)
        bits = np.array([0, 0, 1, 1, 1, 0, 0, 0])
        pred, log = study.path(args, choices, bits, 0.05)
        np.testing.assert_allclose(pred, 0.5)
        expected = np.ones(16)
        expected[steps] = np.where(bits, 0.05, 0.95)
        np.testing.assert_allclose(np.exp(log), np.cumprod(expected))
        _, flip = study.predict(args, choices, bits, {})
        for j in range(8):
            prior = np.array([0.8] + [0.2 / 36] * 36)
            for k in range(j + 1):
                prior *= np.where(study.INTERVALS[:, k] == bits[k], 0.95, 0.05)
            self.assertAlmostEqual(
                flip[j], prior[study.INTERVALS[:, j]].sum() / prior.sum(), places=12
            )
        bits[5:] = 1
        _, alt = study.predict(args, choices, bits, {})
        np.testing.assert_array_equal(flip[:5], alt[:5])
