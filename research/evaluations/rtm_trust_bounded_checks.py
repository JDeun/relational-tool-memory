import unittest

import rtm_trust_bounded as model
import torch


class Bounded(unittest.TestCase):
    def test_size_and_gradient(self):
        x = torch.zeros(5, dtype=torch.float64)
        torch.testing.assert_close(
            torch.autograd.functional.jacobian(lambda a: model.limit(a, 0.1), x),
            torch.eye(5, dtype=torch.float64),
        )
        v = torch.tensor([[0.0, 1.0, 0.0], [1e3, -1e4, -1e5]])
        bounded = model.limit(v, 0.25)
        self.assertTrue((bounded.norm(dim=1) <= 0.250001).all())
        torch.testing.assert_close(bounded[0, 1], torch.tensor(1 / 17**0.5))

    def test_gram(self):
        rng = torch.Generator().manual_seed(140201)
        u = torch.randn((8, 128), generator=rng)
        w = torch.randn((8, 8), generator=rng, requires_grad=True)
        x = torch.cat([torch.randn((8, 8), generator=rng), torch.arange(8)[:, None]], 1)
        s = model.routed(x, w, model.gram(u), 2.0)
        z = x[:, :8] @ w
        expected = z.diag() / torch.sqrt(1 + ((4 * z @ u) / 2).square().sum(1))
        torch.testing.assert_close(s, expected)
        torch.testing.assert_close(
            torch.autograd.grad(s.sum(), w)[0],
            torch.autograd.grad(expected.sum(), w)[0],
        )
        self.assertTrue(
            torch.equal(model.routed(x, w * 0, model.gram(u), 2.0), torch.zeros_like(s))
        )
