"""Tests for folded projections, cost accounting and strict acceptance."""

import unittest

import numpy as np
import rtm_carry_online_current_trust_folded_score as score
import torch

fold = score.folded


class Folded(unittest.TestCase):
    def test_times(self):
        t = np.ones((2, 6))
        t[1] = 0.7
        self.assertTrue(fold.faster(t))
        t[1, -1] = 1.0
        self.assertFalse(fold.faster(t))
        t[1] = 0.71
        self.assertFalse(fold.faster(t))

    def test_bounds(self):
        e = {"reader": 1e-8, "weight": 1e-10, "prediction": 1e-10, "mean": 1e-12}
        self.assertTrue(score.decision(e, True))
        self.assertFalse(score.decision(e, False))
        for k, v in e.items():
            self.assertFalse(score.decision({**e, k: 1.01 * v}, True))

    def test_projection_and_gradients(self):
        rng = torch.Generator().manual_seed(2495)

        def normal(n, m):
            return torch.randn((n, m), generator=rng, dtype=torch.float64)

        r, v, weight, w = normal(1, 32), normal(7, 32), normal(1, 32), normal(32, 20)
        c = normal(15, 7).requires_grad_()
        residual = r + c @ v
        scale = torch.rsqrt(residual.square().mean(-1, keepdim=True) + 1e-6)
        direct = ((residual * scale) * (1 + weight)) @ w
        basis = (torch.cat((r, v)) * (1 + weight)) @ w
        compact = (torch.cat((torch.ones_like(c[:, :1]), c), 1) @ basis) * scale
        torch.testing.assert_close(compact, direct, rtol=0, atol=1e-12)
        a = torch.autograd.grad(direct.sum(), c, retain_graph=True)[0]
        b = torch.autograd.grad(compact.sum(), c)[0]
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)

    def test_macs(self):
        m = fold.macs()
        self.assertEqual(
            m["original"] - m["folded"], 4 * (2 * (1024 - 17) * 3584 - 1024)
        )
        self.assertEqual(m["prepare"], 2 * 17 * 1024 * 3584)


if __name__ == "__main__":
    unittest.main()
