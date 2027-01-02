import unittest
from types import SimpleNamespace

import torch

from research.runtime.rtm_projected_interaction import ProjectedInteraction


class Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.randn(32, dtype=torch.double)
        self.eps = 1e-6

    def forward(self, x):
        return (
            x
            * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
            * (1 + self.weight)
        )


class Prefix(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(547601)
            mlp = SimpleNamespace(
                gate_proj=torch.nn.Linear(32, 64, bias=False).double(),
                up_proj=torch.nn.Linear(32, 64, bias=False).double(),
                down_proj=torch.nn.Linear(64, 32, bias=False).double(),
                act_fn=torch.nn.SiLU(),
            )
            block = SimpleNamespace(mlp=mlp, post_attention_layernorm=Norm())
            self.base = SimpleNamespace(
                r=torch.randn(1, 32, dtype=torch.double),
                dictionary=torch.randn(16, 32, dtype=torch.double),
                mass=torch.rand(1, 8, 2, dtype=torch.double) * 0.4,
                last=SimpleNamespace(block=block),
                norm=Norm(),
            )
            self.head = torch.randn(4, 32, dtype=torch.double)
            self.scale = {False: 0.025}
            self.z = torch.randn(17, 8, 2, dtype=torch.double)
            self.fast = ProjectedInteraction(self)

    def logits(self, z):
        a = self.base
        v = torch.exp(4 * torch.tanh(z))
        d = (v - 1) * a.mass
        x = a.r + (d / (1 + d.sum(-1, keepdim=True))).flatten(1) @ a.dictionary
        m = a.last.block.mlp
        h = a.last.block.post_attention_layernorm(x)
        return (
            a.norm(x + m.down_proj(m.act_fn(m.gate_proj(h)) * m.up_proj(h)))
            @ self.head.T
        )

    def test_equivalence(self):
        for x in (self.z, self.z[:1], self.z * 100):
            torch.testing.assert_close(
                self.fast.logits(x), self.logits(x), atol=1e-11, rtol=0
            )
            a, b, c, d = [
                self.logits(x * x.new_tensor(mask))
                for mask in ([1, 1], [1, 0], [0, 1], [0, 0])
            ]
            v = (a - b) - (c - d)
            torch.testing.assert_close(
                self.fast.score(x, "internal"),
                (v - v.mean(-1, keepdim=True)) / 0.025,
                atol=1e-10,
                rtol=0,
            )

    def test_ablations(self):
        for mask in ([0, 1], [1, 0], [0, 0]):
            self.assertLess(
                self.fast.score(self.z * self.z.new_tensor(mask), "internal")
                .abs()
                .max()
                .item(),
                1e-10,
            )
        with self.assertRaises(ValueError):
            self.fast.score(self.z, "direct")

    def test_reject_bias(self):
        self.base.last.block.mlp.gate_proj = torch.nn.Linear(32, 64).double()
        with self.assertRaises(ValueError):
            ProjectedInteraction(self)
