"""Check centering and the distinction between persistent and one-step scores."""

import unittest

import rtm_carry_online_conditional as study
import torch


class ConditionalTrust(unittest.TestCase):
    def test_weighted_center(self):
        rng = torch.Generator().manual_seed(2098)
        x = torch.randn((7, 9, 8, 2, 8), dtype=torch.float64, generator=rng)
        mu = study.center(x)
        self.assertEqual(mu.shape, (8, 2, 8))
        self.assertLess(study.center(x - mu).abs().max(), 1e-12)
        torch.testing.assert_close(mu, (0.5 * x[:, 0] + 0.5 * x[:, 1:].mean(1)).mean(0))

    def test_only_extra_expires(self):
        t = torch.arange(4, 64, 8)
        base = torch.linspace(0.1, 0.8, 8, dtype=torch.float64)
        extra = -base / 2
        m = torch.full((64, 8), 0.08, dtype=base.dtype)
        h = m * 0.7
        p = torch.full((64,), 0.45, dtype=base.dtype)
        project = study.model.project
        q = project(extra, m, h, p, t, persistent=base, latest=True)
        for k in range(9):
            start = t[k - 1] if k else 0
            end = t[k] if k < 8 else 64
            v = base.clone()
            if k:
                v[k - 1] += extra[k - 1]
            expected = project(v, m, h, p, t)
            torch.testing.assert_close(
                q[start:end], expected[start:end], rtol=0, atol=1e-12
            )
        torch.testing.assert_close(
            project(extra, m, h, p, t, persistent=base),
            project(base + extra, m, h, p, t),
            rtol=0,
            atol=1e-12,
        )
        torch.testing.assert_close(
            project(extra * 0, m, h, p, t, persistent=base, latest=True),
            project(base, m, h, p, t),
            rtol=0,
            atol=1e-12,
        )
