import unittest

import torch
from rtm_migration_gate498 import (
    NODES,
    Gates,
    derivative,
    distill,
    evaluate,
    index,
    prompt,
)
from torch import nn
from torch.nn import functional as F


def fake():
    torch.manual_seed(21)
    layer = nn.Module()
    layer.post_attention_layernorm = nn.LayerNorm(12)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(12, 20, bias=False)
            self.up_proj = nn.Linear(12, 20, bias=False)
            self.down_proj = nn.Linear(20, 12, bias=False)
            self.act_fn = F.silu

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    layer.mlp = MLP()
    return Gates(
        torch.randn(20, 12),
        layer.requires_grad_(False),
        torch.randn(3, 12),
        torch.randn(12),
        10,
    )


class GateTest(unittest.TestCase):
    def test_fold(self):
        g = fake()
        d = torch.randn(10)
        for i in range(20):
            torch.testing.assert_close(
                g.full(i, d), g.reduced(i, d), atol=3e-6, rtol=2e-5
            )
            self.assertEqual(int(g.full(i, d).argmax()), int(g.unfolded(i, d).argmax()))
            torch.testing.assert_close(
                g.full(i, d * 0), g.base[i], atol=3e-6, rtol=2e-5
            )

    def test_slope(self):
        x = torch.linspace(-5.0, 5.0, 21, requires_grad=True)
        torch.testing.assert_close(
            derivative(x), torch.autograd.grad(F.silu(x).sum(), x)[0]
        )

    def test_train(self):
        g = fake()
        rows = [
            (n, [float(j == i) for j in range(41)], i % 2, (0, 1, 2))
            for i, n in enumerate(NODES)
        ]
        with torch.enable_grad():
            nets = [distill(g, rows, flag, steps=3) for flag in (False, True)]
        a = evaluate(g, *nets, 0, rows[0][1])
        b = evaluate(g, *nets, 0, rows[1][1])
        again = evaluate(g, *nets, 0, rows[0][1])
        self.assertNotEqual(a[1], b[1])
        self.assertTrue(torch.equal(a[2], again[2]))

    def test_prompt(self):
        choices = [
            (n, l, h) for h in (False, True) for l in ("en", "ko") for n in NODES
        ]
        self.assertEqual(len({prompt(*item) for item in choices}), 12)
        self.assertEqual([index(*v) for v in choices], list(range(12)))
