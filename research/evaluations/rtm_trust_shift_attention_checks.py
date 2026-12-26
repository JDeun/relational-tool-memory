"""Mechanism checks that need no checkpoint and no tool outcomes."""

import unittest

import rtm_trust_shift_train as train
import torch


class AttentionChecks(unittest.TestCase):
    def test_softmax_identity(self):
        rng = torch.Generator().manual_seed(141203)

        def random(*shape):
            return torch.randn(shape, generator=rng, dtype=torch.float64)

        base = random(1, 8, 22)
        values = random(1, 8, 22, 6)
        w = base.softmax(-1)
        p = train.adapter.POSITIONS
        avg = (w[..., None] * values).sum(2)
        delta = values[:, :, p] - avg[:, :, None]
        z = random(8, 8, 2).requires_grad_()
        coef = train.adapter.coefficients(z, w[..., p])
        replay = avg + (coef[..., None] * delta).sum(2)
        raw = base.expand(8, -1, -1).clone()
        raw[:, :, p] += 4 * z.tanh()
        full = (raw.softmax(-1)[..., None] * values).sum(2)
        torch.testing.assert_close(full, replay, atol=1e-12, rtol=0)
        grad, other = [torch.autograd.grad(y.sum(), z)[0] for y in (full, replay)]
        torch.testing.assert_close(grad, other, atol=1e-12, rtol=0)

    def test_independent(self):
        x = torch.eye(8)
        z = train.adapter.write(x, torch.ones(8, 8))
        self.assertEqual(z.shape, (8, 8, 2))
        for n, cols in enumerate(train.adapter.INDICES):
            self.assertTrue((z[list(cols), :, n] == 1).all())
            self.assertTrue((z[list(cols), :, 1 - n] == 0).all())

    def test_odds(self):
        x = torch.zeros(5, 8, dtype=torch.float64)
        x[:, 2] = torch.linspace(-1, 1, 5)
        x[:, 3] = x[:, 2]
        base = (x[:, 2] + 1) / 2
        torch.testing.assert_close(train.adjust(x, torch.zeros(5)), base)
        s = torch.arange(-2, 3, dtype=torch.float64)
        torch.testing.assert_close(
            train.adjust(x, s),
            torch.sigmoid(torch.logit(base) + 0.5 * torch.tanh(2 * s)),
        )
