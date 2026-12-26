"""R1365–68. Causality, local derivative, hard withdrawal and reversal checks."""

import unittest

import numpy as np
import rtm_trust_local_fit as fit
import torch


class LocalTrustChecks(unittest.TestCase):
    def test_inputs(self):
        rng = np.random.default_rng(136701)
        a, b = rng.random((2, 5, 64))
        d = rng.normal(size=(5, 64))
        initial = fit.data.features(d, a, b)
        for t in (1, 31, 63):
            new = [z.copy() for z in (d, a, b)]
            for v in new:
                v[:, t:] = 0.0
            for before, after in zip(initial, fit.data.features(*new), strict=True):
                np.testing.assert_array_equal(before[:, :t], after[:, :t])
        np.testing.assert_allclose(initial[1], d.cumsum(-1))
        with self.assertRaises(AssertionError):
            fit.data.features(d, a, b + 1.0)

    def test_derivative(self):
        g = torch.randn(1024, generator=torch.Generator().manual_seed(136702))
        q = fit.qwen.basis(g)
        torch.testing.assert_close(
            (q @ q.T) * g.square().sum(), torch.eye(8), rtol=0, atol=1e-6
        )
        w = torch.zeros(8, 8, requires_grad=True)
        x = torch.eye(8)
        y = torch.sin(((x @ w) @ q) @ g)
        tangent = fit.direct("linear", x, w)
        torch.testing.assert_close(
            torch.autograd.grad(y.sum(), w)[0],
            torch.autograd.grad(tangent.sum(), w)[0],
            atol=1e-6,
            rtol=0,
        )

    def test_withdraw(self):
        x = torch.zeros(4, 8)
        x[:, 2:4] = torch.tensor([[1.0, -1.0], [-1.0, 1.0], [0.5, 0.5], [0.0, 0.5]])
        d = torch.tensor([0.1, -0.1, 500.0, -500.0])
        raw = torch.tensor([-1.0, 0.0, 1.0, 1.0])
        p = fit.predict(x, d, raw)
        off = fit.predict(x, torch.full_like(d, -torch.inf), raw)
        torch.testing.assert_close(off, (x[:, 3] + 1) / 2, rtol=0, atol=0)
        torch.testing.assert_close(p, fit.predict(x, d, raw), rtol=0, atol=0)
        self.assertEqual(p[2], 0.75)
        for name in fit.KINDS:
            z = fit.direct(name, x, torch.zeros(8, 8))
            torch.testing.assert_close(z, torch.zeros_like(raw), rtol=0, atol=0)
