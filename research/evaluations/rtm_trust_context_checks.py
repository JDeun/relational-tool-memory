import unittest

import rtm_trust_context as ctx
import torch


class ContextChecks(unittest.TestCase):
    def test_no_future(self):
        a = torch.zeros((2, 64))
        a[0, 0:2] = -2
        a[1, 0:2] = 2
        flags = ctx.states(a)
        self.assertEqual(flags[:, 0].tolist(), [3, 6])
        self.assertEqual(flags[:, 4].tolist(), [4, 5])
        self.assertEqual(flags[:, 6].tolist(), [4, 4])
        self.assertEqual(len(set(map(ctx.prompt, range(8)))), 8)
        for cutoff in range(64):
            b = a.clone()
            b[:, cutoff:] = 12
            self.assertTrue(torch.equal(flags[:, :cutoff], ctx.states(b)[:, :cutoff]))
        a[1, :] = 0
        self.assertEqual(ctx.states(a)[1].unique().tolist(), [4])

    def test_gradient(self):
        r = torch.Generator().manual_seed(139801)
        g = torch.randn((8, 16), generator=r)
        u, gap = ctx.basis(g)
        self.assertLess(gap, 1e-5)
        x = torch.cat([torch.randn((8, 8), generator=r), torch.arange(8)[:, None]], 1)
        w = torch.randn((8, 8), generator=r)
        delta = (ctx.SCALE * x[:, :8] @ w) @ u
        torch.testing.assert_close(
            (delta * g).sum(1) / ctx.SCALE, ctx.linear(x, w), atol=2e-6, rtol=1e-6
        )
        with self.assertRaises(AssertionError):
            ctx.basis(torch.ones_like(g))

    def test_reversal(self):
        x = torch.cat([torch.eye(8), torch.arange(8)[:, None]], 1)
        w = torch.eye(8)
        torch.testing.assert_close(ctx.linear(x, w), torch.ones(8))
        x[:, 8] = 7 - x[:, 8]
        torch.testing.assert_close(ctx.linear(x, w), torch.zeros(8))
