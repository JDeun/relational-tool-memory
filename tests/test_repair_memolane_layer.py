"""Structural controls for writes strictly before the prediction position."""

import unittest
from types import SimpleNamespace

import torch
from rtm_repair_memolane_layer import capture, logits
from torch import nn
from torch.nn.functional import scaled_dot_product_attention


class ToyBlock(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention
        self.mlp = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 2))
        with torch.no_grad():
            for layer in (self.mlp[0], self.mlp[2]):
                layer.weight.copy_(torch.eye(2))
                layer.bias.zero_()

    def forward(self, hidden_states, scale, *, offset):
        self.seen = hidden_states
        if self.attention:
            # Zero keys and queries give the exact causal prefix mean.
            zeros = torch.zeros_like(hidden_states)
            hidden_states = scaled_dot_product_attention(
                zeros, zeros, hidden_states, is_causal=True
            )
        return self.mlp(hidden_states) * scale + offset


class ToyNet(nn.Module):
    def __init__(self, attention=False, named=False):
        super().__init__()
        self.block = ToyBlock(attention)
        self.named = named
        self.calls = 1
        self.fail = False

    def forward(self, *, input_ids, use_cache, logits_to_keep):
        if use_cache or logits_to_keep != 1:
            raise AssertionError("Unexpected forward options")
        self.original = torch.stack((input_ids, input_ids + 1), dim=-1).float()
        h = self.original
        for _ in range(self.calls):
            if self.named:
                h = self.block(hidden_states=h, scale=2, offset=1)
            else:
                h = self.block(h, 2, offset=1)
        if self.fail:
            raise RuntimeError("Failure after hook")
        return SimpleNamespace(logits=torch.cat((h, -h), dim=-1)[:, -1:])


class Lane(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        self.pos = torch.tensor([[2, 0], [0, 1]])
        self.values = torch.arange(10, 18).reshape(2, 2, 2).float()

    def test_native_and_patched(self):
        original = torch.stack((self.x, self.x + 1), dim=-1).float()
        expected = original.clone()
        expected[0, 2], expected[0, 0] = self.values[0]
        expected[1, 0], expected[1, 1] = self.values[1]
        for named in (False, True):
            for attention in (False, True):
                with self.subTest(named=named, attention=attention):
                    net = ToyNet(attention, named)
                    clean = logits(net, self.x, None, None, None)
                    self.assertEqual(clean.shape, (2, 4))
                    native = capture(net, self.x, net.block, self.pos)
                    torch.testing.assert_close(
                        native, torch.stack([original[0, [2, 0]], original[1, [0, 1]]])
                    )
                    args = net, self.x, net.block, self.pos
                    torch.testing.assert_close(logits(*args, native), clean)
                    edited = logits(*args, self.values)
                    torch.testing.assert_close(net.original, original)
                    torch.testing.assert_close(net.block.seen, expected)
                    if attention:
                        last = expected.mean(1) * 2 + 1
                        torch.testing.assert_close(edited, torch.cat((last, -last), 1))
                        self.assertTrue((edited != clean).all())
                    else:
                        self.assertTrue(torch.equal(edited, clean))
                    self.assertFalse(net.block._forward_pre_hooks)
                    torch.testing.assert_close(logits(net, self.x), clean)

    def test_invalid_positions(self):
        net = ToyNet()
        for positions in (
            self.pos.int(),
            self.pos[:1],
            self.pos[:, 0],
            self.pos[:, :0],
            self.pos.to("meta"),
            torch.tensor([[1, 1], [0, 1]]),
            torch.tensor([[0, 1], [-1, 1]]),
            torch.tensor([[1, 3], [2, 0]]),
            torch.tensor([[1, 4], [2, 0]]),
        ):
            with self.assertRaises(ValueError):
                capture(net, self.x, net.block, positions)
            with self.assertRaises(ValueError):
                logits(net, self.x, net.block, positions, self.values)
        with self.assertRaises(ValueError):
            capture(net, self.x, None, self.pos)
        with self.assertRaises(ValueError):
            logits(net, self.x, None, self.pos, self.values)

    def test_invalid_replacements(self):
        net = ToyNet()
        for values in (
            None,
            self.values.double(),
            self.values[:1],
            self.values[:, :1],
            self.values[..., :1],
            self.values.to("meta"),
        ):
            with self.assertRaises(ValueError):
                logits(net, self.x, net.block, self.pos, values)
            self.assertFalse(net.block._forward_pre_hooks)

    def test_hook_lifecycle(self):
        net = ToyNet()
        for fn, args in ((capture, ()), (logits, (self.values,))):
            for net.calls in (0, 2):
                with self.assertRaises(ValueError):
                    fn(net, self.x, net.block, self.pos, *args)
                self.assertFalse(net.block._forward_pre_hooks)
            net.calls, net.fail = 1, True
            with self.assertRaisesRegex(RuntimeError, "Failure after hook"):
                fn(net, self.x, net.block, self.pos, *args)
            self.assertFalse(net.block._forward_pre_hooks)
            net.fail = False
