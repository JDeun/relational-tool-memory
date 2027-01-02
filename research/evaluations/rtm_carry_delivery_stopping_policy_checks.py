"""Check prefix indexing and the one-use constraint independently of the scorer."""

import unittest

import numpy as np
import rtm_carry_delivery_stopping_policy as policy
import torch


class TimingTests(unittest.TestCase):
    def test_survival(self):
        scores = torch.linspace(-2, 2, 254, dtype=torch.float64, requires_grad=True)
        prob = policy.probabilities(scores)
        expected = np.zeros((8, 256))
        for word in range(256):
            mass = 1.0
            for j in range(7):
                count = 2 ** (j + 1)
                value = float(scores[count - 2 + (word % count)].detach())
                p = 1 / (1 + np.exp(-2 * value))
                expected[j, word] = mass * p
                mass *= 1 - p
            expected[-1, word] = mass
        np.testing.assert_allclose(prob.detach().numpy(), expected, rtol=0, atol=1e-14)
        prob[-1].sum().backward()
        self.assertTrue((scores.grad < 0).all())

    def test_unseen_future(self):
        x = torch.zeros(1, 254, 2, 8, dtype=torch.float64)
        s = torch.zeros(1, 254, dtype=torch.float64)
        self.assertTrue((policy.choose(x, s) == 7).all())
        x[0, 14:30, 1, 5] = 0.01
        x[0, 2, 1, 5] = 0.02
        before = policy.choose(x, s)
        target = torch.where(torch.arange(256) % 4 == 0, 1, 3)
        torch.testing.assert_close(before[0], target)
        x[0, 30:, 1, 5] = 0.25
        s[0, 30:] = 10
        torch.testing.assert_close(policy.choose(x, s), before)

    def test_direct_capacity(self):
        rows = torch.arange(32, dtype=torch.float64).reshape(2, 2, 8)
        w = policy.initial("mlp").requires_grad_()
        self.assertEqual(w.numel(), 127)
        self.assertEqual(policy.initial("internal").numel(), 128)
        y = policy.read(None, rows, "mlp", w)
        self.assertTrue((y == 0).all())
        y.sum().backward()
        self.assertTrue(w.grad.isfinite().all() and w.grad.abs().max() > 0)
