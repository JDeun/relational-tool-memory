import unittest

import rtm_trust_ridge as model
import torch


class Ridge(unittest.TestCase):
    def test_derivative(self):
        rng = torch.Generator().manual_seed(140401)
        g = torch.randn((8, 48), generator=rng)
        g[7] = g[0]
        u, info = model.directions(g)
        self.assertLessEqual(info["maxGain"], 0.5 / info["lambda"] + 1e-9)
        x = torch.cat([torch.randn((8, 8), generator=rng), torch.arange(8)[:, None]], 1)
        f = model.direct(u, g, 1.0)["ridge_direct"]
        w = torch.randn((8, 8), generator=rng, requires_grad=True)
        delta = model.bounded.limit((4 * x[:, :8] @ w) @ u, 1.0)
        p = f(x, w)
        ref = (delta * g).sum(1) / 4
        torch.testing.assert_close(p, ref)
        torch.testing.assert_close(
            torch.autograd.grad(p.sum(), w)[0], torch.autograd.grad(ref.sum(), w)[0]
        )

    def test_damping(self):
        g = torch.diag(torch.tensor([4.0, 2.0, 1.0, 0.1, 0.01, 0.001, 1e-6, 0.0]))
        u, _ = model.directions(g)
        torch.testing.assert_close(u[:3, :3].diag(), torch.tensor([0.2, 0.25, 0.2]))
        self.assertLess(float(u[6, 6]), 1e-6)
        self.assertEqual(float(u[7, 7]), 0.0)
        with self.assertRaises(AssertionError):
            model.directions(torch.zeros_like(g))
