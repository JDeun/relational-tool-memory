"""Compare explicit token competition with a prescribed memory share."""

import unittest

import torch
from rtm_repair_memodaykeys_budget import normalized_logits, split_mass


class BudgetTest(unittest.TestCase):
    def test_zero_one_and_sharp_keys(self):
        s = torch.tensor([-1000.0, -2.0, 0.0, 2.0, 1000.0], dtype=torch.float64)
        score = torch.stack([s, -s], -1)
        text = torch.stack([s * 0.7, -s, torch.zeros_like(s)], -1)
        text[:, 1] = -torch.inf
        for g in (0.0, 1e-8, 0.03, 0.5, 0.99, 1.0):
            budget = torch.full_like(s, g)
            prob = normalized_logits(text, score, budget).softmax(-1)
            group = split_mass(score, budget)
            torch.testing.assert_close(
                prob[:, :-2],
                (1 - budget[:, None]) * text.softmax(-1),
                atol=1e-14,
                rtol=1e-12,
            )
            torch.testing.assert_close(
                prob[:, -2:], group[:, 1:], atol=1e-14, rtol=1e-12
            )
            torch.testing.assert_close(group[:, 1:].sum(-1), budget)
            self.assertTrue((prob[:, 1] == 0).all())
            if not g:
                self.assertTrue((prob[:, -2:] == 0).all())
            if g == 1:
                self.assertTrue((prob[:, :-2] == 0).all())

    def test_native_and_grouped_gradients(self):
        rng = torch.Generator().manual_seed(8545)
        x = torch.randn(
            4, 8, 11, dtype=torch.float64, generator=rng, requires_grad=True
        )
        k = torch.randn(4, 8, 2, dtype=torch.float64, generator=rng, requires_grad=True)
        g = (
            0.05 + 0.9 * torch.rand(4, 8, dtype=torch.float64, generator=rng)
        ).requires_grad_()
        v = torch.randn(
            4, 8, 13, 6, dtype=torch.float64, generator=rng, requires_grad=True
        )
        native = normalized_logits(x, k, g).softmax(-1).unsqueeze(-2) @ v
        text = x.softmax(-1).unsqueeze(-2) @ v[..., :11, :]
        grouped = split_mass(k, g).unsqueeze(-2) @ torch.cat(
            [text, v[..., 11:, :]], dim=-2
        )
        torch.testing.assert_close(native, grouped)
        a = torch.autograd.grad(native.square().sum(), (x, k, g, v))
        b = torch.autograd.grad(grouped.square().sum(), (x, k, g, v))
        for first, second in zip(a, b, strict=True):
            torch.testing.assert_close(first, second)

    def test_invalid_inputs(self):
        for g in (-0.001, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                split_mass(torch.zeros(2), torch.tensor(g))
        with self.assertRaises(ValueError):
            normalized_logits(
                torch.full((3,), -torch.inf), torch.ones(2), torch.tensor(0.2)
            )
