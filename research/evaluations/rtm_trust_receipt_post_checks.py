"""Independent one-flip loss, gradient and no-write checks for R1512."""

import unittest

import numpy as np
import rtm_trust_receipt_post as post
import torch


class PostTests(unittest.TestCase):
    def test_block(self):
        rng = np.random.default_rng(1512)
        y = torch.tensor(rng.integers(2, size=(16, 64)))
        bit = torch.tensor(rng.integers(2, size=16))
        p = torch.tensor(rng.random((16, 64, 2)), requires_grad=True)
        loss, flip = post.risk(p, y, bit)
        costs = []
        for k in range(-1, 16):
            v = bit.clone()
            if k >= 0:
                v[k] = 1 - v[k]
            costs.append(((p[torch.arange(16), :, v] - y) ** 2).mean())
        ref = (costs[0] + torch.stack(costs).max()) / 2
        self.assertEqual(flip, int(torch.stack(costs).argmax()) - 1)
        torch.testing.assert_close(loss, ref)
        torch.testing.assert_close(
            torch.autograd.grad(loss, p)[0], torch.autograd.grad(ref, p)[0]
        )
        self.assertEqual(post.risk(p[:, :, :1].expand_as(p), y, bit)[1], -1)

    def test_neutral(self):
        r = torch.tensor([[[0.5, 0.5], [0.1, 0.9], [0.99, 0.01]]], dtype=torch.double)
        p = torch.full((1, 3), 0.5, dtype=torch.double)
        d = torch.tensor(
            [[[0.0, 0.0], [0.45, -0.05], [-0.001, 0.099]]], dtype=torch.double
        )
        s = torch.zeros_like(r)
        out = post.predict((p, d, r), s)
        torch.testing.assert_close(out, p[..., None] + d * 14 * r / (1 + 14 * r))
        s[:, :, 0] = 1
        other = post.predict((p, d, r), s)
        torch.testing.assert_close(other[:, :, 1], out[:, :, 1])
        torch.testing.assert_close(other[:, 0, :], out[:, 0, :])

    def test_split_gradient(self):
        rng = np.random.default_rng(151201)
        x = torch.tensor(rng.random((96, 8)), dtype=torch.double)
        w = torch.tensor(rng.normal(size=(8, 8)), requires_grad=True)
        y = torch.tensor(rng.integers(2, size=(8, 6)))
        bit = torch.tensor(rng.integers(2, size=8))

        def read(x):
            return post.fit.fit.direct("bilinear", x, w).sigmoid()

        s = read(x)
        loss, _ = post.risk(s.view(8, 6, 2), y, bit)
        direct = torch.autograd.grad(loss, w)[0]
        z = s.detach().requires_grad_(True)
        g = torch.autograd.grad(post.risk(z.view(8, 6, 2), y, bit)[0], z)[0]
        for a, b in zip(x.split(16), g.split(16), strict=True):
            read(a).backward(b)
        torch.testing.assert_close(w.grad, direct)
