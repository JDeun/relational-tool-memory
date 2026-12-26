"""Structural checks on shared cause and outcome updates."""

import unittest

import rtm_exchange_fit as update
import torch


class Exchange(unittest.TestCase):
    def test_parity_and_gradient(self):
        generator = torch.Generator().manual_seed(990)
        x = torch.rand(32, 3, 2, generator=generator, dtype=torch.float64)
        x /= x.sum((-1, -2), keepdim=True)
        x[:, 1, :] = 0
        x /= x.sum((-1, -2), keepdim=True)
        s = torch.randn(32, 3, generator=generator, requires_grad=True)
        t = torch.randn(32, 3, generator=generator, requires_grad=True)
        for mode in ("both", "cause", "outcome"):
            p = update.forecast(x, *update.axes(s, t), mode)
            q = update.forecast(x.flip(-1), *update.axes(t, s), mode)
            torch.testing.assert_close(p + q, torch.ones_like(q), rtol=0, atol=1e-12)
            p.sum().backward()
            for g in (s.grad, t.grad):
                self.assertTrue(g.isfinite().all())
                self.assertLess(float(g[:, 1].abs().max()), 1e-12)
                g.zero_()

    def test_cause_offset_and_inactive(self):
        x = torch.tensor([[[0.1, 0.4], [0.3, 0.1], [0.1, 0]]], dtype=torch.float64)
        z = torch.zeros(1, 3)
        for mode in ("both", "cause", "outcome"):
            self.assertAlmostEqual(update.forecast(x, z + 8, z, mode).item(), 0.5)
