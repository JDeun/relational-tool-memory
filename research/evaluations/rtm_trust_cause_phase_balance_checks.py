"""Check the exact phase objective, unchanged update schedule and frozen evaluation."""

import unittest

import numpy as np
import rtm_trust_cause_phase_balance as trial
import torch


class Phase(unittest.TestCase):
    def test_weighted_loss(self):
        group = np.repeat(np.arange(5), [51, 3, 2, 7, 1])
        v = np.random.default_rng(1768).random(64)
        weights = trial.weights(group).numpy()
        expected = 0.5 * (v.mean() + np.mean([v[group == k].mean() for k in range(5)]))
        self.assertAlmostEqual(np.mean(weights * v), expected)
        self.assertAlmostEqual(weights.mean(), 1)
        with self.assertRaises(AssertionError):
            trial.weights(group[:-1])

    def test_default_equivalence(self):
        rng = torch.Generator().manual_seed(1768)
        x = torch.rand((2, 64, 16), generator=rng, dtype=torch.float64)
        x[:, :, :8] /= 2 * x[:, :, :8].sum(-1, keepdims=True)
        y = torch.rand(64, generator=rng, dtype=x.dtype)
        m = torch.tensor([[0.25] * 64, [0.125] * 64], dtype=x.dtype)
        order = torch.arange(64).reshape(2, 32)

        class Reader:
            def score(self, z, k):
                return trial.fit.net.Reader.score(None, z, k)

        args = (Reader(), "direct", x, m, y, order)
        a = trial.fit.fit(*args)
        b = trial.fit.fit(*args, torch.ones_like(y))
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertEqual(a[1:3], b[1:3])
