"""Test the differentiable constraint against the independent NumPy projection."""

import unittest

import numpy as np
import rtm_trust_cause_conditional_score as score
import torch

fit = score.fit


class ConditionalChecks(unittest.TestCase):
    def test_within_state_projection(self):
        g = torch.Generator().manual_seed(168301)
        x = torch.rand((12, 2, 8), dtype=torch.float64, generator=g)
        x[0, 1, 2:6] = 0
        x = x.div(2 * x.sum(-1, keepdim=True)).flatten(1)
        s = torch.randn((12, 4), dtype=x.dtype, generator=g, requires_grad=True)
        v = fit.revise(x, s)
        full = fit.net.base.revise(x, s)
        ref = score.transfer.cause_only(
            2 * x[:, 8:].numpy().reshape(-1, 4, 2), full.detach().numpy()
        )
        np.testing.assert_allclose(v.detach().numpy(), ref, atol=1e-12, rtol=0)
        torch.autograd.gradcheck(lambda t: fit.revise(x, t), (s,))
        self.assertEqual(fit.conditional(v)[0].item(), 0.5)
        v[..., 1].sum().backward()
        self.assertTrue(torch.isfinite(s.grad).all())
        self.assertFalse(s.grad[:, [0, 3]].any())
        self.assertFalse(s.grad[0].any())

    def test_live_rows_only(self):
        out = torch.ones(4, 4, 2, dtype=torch.float64) / 8
        state = torch.eye(4, dtype=out.dtype)
        self.assertEqual(fit.cause_loss(out, state).item(), 0.125)
        state[1:3] = 0.5 * state[1:3].sum(0)
        self.assertEqual(fit.cause_loss(out, state).item(), 0.0)
        out[0, 1] = 0
        self.assertEqual(fit.cause_loss(out, state).item(), 0.0)

    def test_active_score(self):
        ph = np.arange(4096).reshape(4, 2, 8, 64) % 5
        correct = np.eye(4)[ph.clip(max=3)]
        wrong = correct[..., [0, 2, 1, 3]]
        m = score.conditional_metrics(
            {"internal": correct, "flip": wrong}, ph, np.ones((3, 64))
        )
        self.assertEqual(m["brier"]["internal"]["active"], 0)
        self.assertEqual(m["vs"]["flip"]["active"]["gain"], 1)
