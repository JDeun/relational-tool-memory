"""Verify residual training, projections and sufficient statistics."""

import unittest

import numpy as np
import rtm_carry_delivery_reliability_residual as train
import torch

direct = train.direct


class ResidualChecks(unittest.TestCase):
    def test_zero_and_both_orientations(self):
        state = torch.tensor(
            [[0.25, 0.3, 0.7], [0.25, 0.7, 0.3], [0.1, 0.5, 0.5]], dtype=torch.double
        )
        z, a, b = state.unbind(-1)
        keep = a + z * (b - a)
        s = torch.tensor([[-2.0], [0.0], [2.0]], dtype=torch.double)
        p = direct.project(state, s, keep)
        torch.testing.assert_close(
            p, torch.stack([torch.minimum(a, b), keep, torch.maximum(a, b)])
        )
        limited = direct.project(state, s, keep, True)
        l, r = [a + torch.sigmoid(torch.logit(z) + u) * (b - a) for u in (-1, 1)]
        torch.testing.assert_close(
            limited, torch.stack([torch.minimum(l, r), keep, torch.maximum(l, r)])
        )
        self.assertTrue(torch.equal(p[1], keep))
        self.assertTrue(torch.equal(limited[1], keep))

    def test_unclipped_gradient(self):
        s = torch.tensor([0.5, -0.5], requires_grad=True)
        p = torch.tensor([0.7, 0.1])
        y = torch.tensor([0.0, 1.0])
        loss = (train.unconstrained(None, s, p) - y).square().sum()
        loss.backward()
        torch.testing.assert_close(s.grad, 2 * (s.detach() - (y - p)))

    def test_weighted_equations(self):
        rng = np.random.default_rng(202501)
        x = torch.from_numpy(rng.normal(size=(4, 2, 5, 2, 8)))
        keep = torch.from_numpy(rng.random((4, 2, 5)))
        y = torch.from_numpy(rng.integers(0, 2, (4, 5)))
        valid = keep > 0.3
        w = torch.tensor([0.7, 0.3], dtype=torch.double)
        g, h = direct.stats((x, None, keep, valid), y, w)
        ref_g = np.zeros_like(g)
        ref_h = np.zeros_like(h)
        for i, j, t in np.argwhere(valid.numpy()):
            a, b = x[i, j, t].numpy()
            f = np.r_[1.0, a, b, np.outer(a, b).ravel()]
            ref_g += float(w[j]) * np.outer(f, f)
            ref_h += float(w[j] * (y[i, t] - keep[i, j, t])) * f
        np.testing.assert_allclose(g, ref_g, atol=1e-12, rtol=0)
        np.testing.assert_allclose(h, ref_h, atol=1e-12, rtol=0)

    def test_projection_bound(self):
        g = torch.Generator().manual_seed(202502)
        state = torch.rand(256, 3, generator=g, dtype=torch.float64)
        z, a, b = state.unbind(-1)
        keep = a + z * (b - a)
        s = torch.randn(256, generator=g, dtype=torch.float64)
        p = direct.project(state, s, keep)
        q = direct.project(state, s, keep, True)
        self.assertTrue(((q - keep).abs() <= (p - keep).abs() + 1e-14).all())
        self.assertTrue(((p - keep) * s >= -1e-14).all())
