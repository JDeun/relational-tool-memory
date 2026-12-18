"""Learning must use both branches and ignore all other prefixes."""

import unittest

import numpy as np
import rtm_carry_delivery_contrast_policy as model
import torch


class ContrastTests(unittest.TestCase):
    def test_only_latest(self):
        z = torch.arange(254, dtype=torch.float64)
        a = model.contrast(z)
        for j in range(7):
            k = 2**j
            torch.testing.assert_close(
                a[2 * k - 2 : 3 * k - 2], torch.full_like(z[:k], -k / 2)
            )
            torch.testing.assert_close(
                a[3 * k - 2 : 4 * k - 2], torch.full_like(z[:k], k / 2)
            )
        torch.testing.assert_close(model.contrast(z + 42), a)

    def test_gradient(self):
        s = torch.zeros(254, dtype=torch.float64, requires_grad=True)
        a = torch.zeros_like(s)
        a[2] = 1
        a[4] = -2
        x = torch.zeros((254, 2, 8), dtype=s.dtype)
        x[:, 1, 5] = 0.01
        loss = model.old.objective(model.policy.logits(x, model.contrast(s)), a)
        loss.backward()
        target = torch.zeros_like(s)
        target[2], target[4] = -3, 3
        torch.testing.assert_close(s.grad, target)

    def test_no_difference_no_change(self):
        x = torch.zeros((2, 254, 2, 8), dtype=torch.float64)
        x[0, 2:4, 1, 5] = 0.01
        off = model.policy.choose(x, torch.zeros_like(x[..., 1, 5])).numpy()
        s = torch.full((2, 254), 1000.0, dtype=x.dtype)
        np.testing.assert_array_equal(model.choose(x, s), off)
        s[1, :2] = torch.tensor([1.0, -1.0])
        x[1, :2, 1, 5] = 0.009
        np.testing.assert_array_equal(model.choose(x, s)[1], np.tile([0, 7], 128))
