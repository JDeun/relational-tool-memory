"""Direct risk integration and switch-bound tests."""

import unittest

import numpy as np
import rtm_carry_delivery_expected as study
import rtm_carry_delivery_policy_bound as bound
import torch


class Expected(unittest.TestCase):
    def test_immediate(self):
        gen = torch.Generator().manual_seed(1915)
        x = torch.rand((3, 16, 4, 2, 8), generator=gen, dtype=torch.float64)
        past, now = x.unbind(-2)
        past[..., 0] = past[..., 0].round()
        z = now[..., 0]
        a, b = now[..., 3], now[..., 4]
        now[..., 2] = (1 - z) * a + z * b
        now[..., 6] = z * (1 - z) * (a - b).square()
        actual, f = study.immediate(x, torch.zeros((3, 4)), torch.ones(3))
        torch.testing.assert_close(
            actual, (torch.where(past[..., 0].bool(), b, a) - 1) ** 2
        )
        _, other = study.immediate(x, torch.ones((3, 4)), torch.zeros(3))
        torch.testing.assert_close(f, other)
        torch.testing.assert_close(
            f,
            (1 - z) * (a * (1 - a) ** 2 + (1 - a) * a**2)
            + z * (b * (1 - b) ** 2 + (1 - b) * b**2),
        )

    def test_prefix_optimum(self):
        q = bound.review.trial.scenarios()[-1]
        loss = np.random.default_rng(1914).random((6, 256))
        for n, g in zip((2, 6), bound.bounds(loss, q), strict=True):
            best = sum(
                min(row[j::16] @ q[j::16] for row in loss[:n]) for j in range(16)
            )
            self.assertAlmostEqual(g, loss[0] @ q - best)
