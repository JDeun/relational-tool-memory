"""Small CPU examples of the two residual layouts and a nonlinear suffix."""

import unittest
from unittest.mock import patch

import rtm_repair_memodayearlygate_layer as layer
import torch
from torch import nn


class MockBlock(nn.Module):
    def __init__(self, gemma):
        super().__init__()
        self.gemma = gemma
        self.pre_feedforward_layernorm = nn.Tanh()
        self.post_attention_layernorm = nn.Sigmoid()
        self.mlp = nn.SiLU()
        self.post_feedforward_layernorm = nn.Tanh()
        self.per_layer_input_gate = nn.Identity()

    def forward(self, x):
        if self.gemma:
            value = self.post_feedforward_layernorm(
                self.mlp(self.pre_feedforward_layernorm(x))
            )
            return self.per_layer_input_gate(x + value)
        return x + self.mlp(self.post_attention_layernorm(x))


class MockNet(nn.Module):
    def __init__(self, gemma):
        super().__init__()
        self.block = MockBlock(gemma)
        self.head = nn.Identity()

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, **kwargs):
        return self.head(self.block(self.embeddings[input_ids]).tanh())


class Compact(unittest.TestCase):
    def test_causal_answer_rows_and_live_exits(self):
        rng = torch.Generator().manual_seed(951810)
        x = torch.randn(32, 4, 5, generator=rng)
        pos = (torch.arange(32).reshape(2, 16), torch.arange(32).reshape(2, 16) % 4)
        coeff = {
            name: (
                torch.randn(2, 1, 5, generator=rng),
                torch.randn(2, 1, generator=rng),
                None,
            )
            for name in ("avgX", "avgZ", "tail", "relevant")
        }
        for gemma in (False, True):
            net = MockNet(gemma)
            net.embeddings = x.reshape(-1, 5)
            ids = torch.arange(128).reshape(32, 4)
            args = net, net.block, gemma, ids, pos
            original = net(ids)
            raw = layer.both(*args, 2, 4)
            a = x[pos]
            mid = layer.project(a.mean(0), coeff, "avgX")
            for tick in range(9):
                pair = layer.both(*args, 0, tick)
                moved = a + (tick / 8 - 0.5) * (a[0] - a[1])
                torch.testing.assert_close(
                    layer.compact(net.block, gemma, moved), pair[0]
                )
                for arm, key in enumerate(("avgZ", "tail")):
                    change = layer.project(
                        pair[arm].mean(0), coeff, key
                    ) - layer.project(raw[arm].mean(0), coeff, key)
                    use = layer.project((a[0] - a[1]).abs(), coeff, "relevant") > 0
                    expected = torch.where(
                        use & (tick != 4) & (change != 0), change, mid
                    )
                    torch.testing.assert_close(
                        layer.decide(*args, arm, tick, coeff), expected
                    )
                torch.testing.assert_close(net(ids), original)

    def test_disabled_route_and_live_ungated(self):
        net = MockNet(False)
        states = torch.ones(2, 16, 5)
        states[1] *= -1
        w = torch.ones(2, 1, 5)
        b = torch.ones(2, 1)
        coeff = {"avgX": (w, b, None), "relevant": (-w, b, None)}
        with patch.object(layer, "early", return_value=states):
            for tick in range(9):
                for arm in (2, 3, 5):
                    y = layer.decide(
                        net, net.block, False, None, None, arm, tick, coeff
                    )
                    target = 1 + (tick / 4 - 1) * 5 if arm == 5 else 1
                    torch.testing.assert_close(y, torch.full_like(y, target))
