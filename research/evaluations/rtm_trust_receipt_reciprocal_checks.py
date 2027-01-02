"""Exercise reciprocal writes and the direct control apart from any responses."""

import unittest

import rtm_trust_receipt_reciprocal as r
import torch


class TestReciprocal(unittest.TestCase):
    def test_identity(self):
        gen = torch.Generator().manual_seed(1516)
        x = torch.randn((8, 2, 8), generator=gen, dtype=torch.double).tanh()
        full = r.couple(x, "rtm")
        torch.testing.assert_close(r.couple(x, "separate"), x)
        self.assertTrue(torch.equal(r.couple(x.flip(1), "rtm"), full.flip(1)))
        for i, k in enumerate(("episode", "relation")):
            y = r.couple(x, k)
            self.assertTrue(torch.equal(y[:, i], x[:, i]))
            self.assertEqual(float(y[:, 1 - i].abs().max()), 0.0)
        product = x[:, 0] * x[:, 1]
        torch.testing.assert_close(full - x, product[:, None].expand_as(x))
        self.assertLessEqual(float(full.abs().max()), 2)

    def test_derivative(self):
        gen = torch.Generator().manual_seed(151601)
        m = (
            torch.randn((3, 2, 8), generator=gen, dtype=torch.double)
            .tanh()
            .requires_grad_()
        )
        self.assertTrue(torch.autograd.gradcheck(lambda z: r.couple(z, "rtm"), m))
        g = torch.autograd.grad(r.couple(m, "rtm")[:, 0].sum(), m)[0]
        torch.testing.assert_close(g[:, 1], m[:, 0])
        torch.testing.assert_close(g[:, 0], 1 + m[:, 1])

    def test_direct(self):
        gen = torch.Generator().manual_seed(151602)
        x = torch.randn((2 * r.post.fit.N, 8), generator=gen)
        ids = torch.tensor([0, 42, 808])
        w = torch.randn(8, 8, generator=gen, requires_grad=True)
        y = r.read(None, None, x, ids, w, "direct")
        both = x[torch.cat([ids, ids + r.post.fit.N])]
        u = (both[:, [0, 2, 3, 7]] @ w[:4]).double().tanh()
        v = (both[:, [1, 4, 5, 6]] @ w[4:]).double().tanh()
        ref = (u + v + 2 * u * v).sum(-1).reshape(2, 3).T / 4
        torch.testing.assert_close(y, ref)
        torch.testing.assert_close(
            torch.autograd.grad(y.sum(), w)[0], torch.autograd.grad(ref.sum(), w)[0]
        )
