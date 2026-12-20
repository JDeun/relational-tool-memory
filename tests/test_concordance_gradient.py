"""Synthetic nonlinear margins with known derivatives at the last block input."""

import unittest
from types import SimpleNamespace

import numpy as np
import rtm_concordance_gradient as gradient
import torch
from torch import nn


def _tok(text, *, return_tensors):
    return SimpleNamespace(input_ids=torch.tensor([[int(t) for t in text.split()]]))


class _Block(nn.Module):
    def forward(self, h, scale):
        return h.square() * scale


class _Frozen(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _Block()
        self.scale = nn.Parameter(torch.tensor([0.5, 1.5]), requires_grad=False)

    def forward(self, *, input_ids, use_cache, logits_to_keep):
        if use_cache or logits_to_keep != 1:
            raise ValueError("Expected a single uncached logit vector")
        x = input_ids.float()
        h = torch.stack((x, 17 - x), dim=-1)
        a, b = self.block(h, self.scale).sum(dim=1).unbind(dim=-1)
        return SimpleNamespace(logits=torch.stack([b, a + b, a], dim=-1)[:, None])


class ConcordanceGradient(unittest.TestCase):
    def setUp(self):
        self.net = _Frozen().eval()
        self.tokens = [[3] * (i % 5) + [1 + i % 16] for i in range(64)]
        self.texts = np.array([" ".join(map(str, row)) for row in self.tokens])

    def test_nonlinear_margin_original_order_and_no_side_effects(self):
        before = self.net.scale.clone()
        with torch.no_grad():
            actual = gradient.fit(self.net, _tok, self.texts, self.net.block, [2, 0])
            self.assertFalse(torch.is_grad_enabled())
        self.assertFalse(self.net.block._forward_pre_hooks)
        self.assertIsNone(self.net.scale.grad)
        self.assertFalse(self.net.scale.requires_grad)
        self.assertTrue(torch.equal(self.net.scale, before))
        self.assertFalse(self.net.training)

        last = np.array([row[-1] for row in self.tokens])
        g = np.column_stack((last, -3 * (17 - last)))
        ab = [
            [sum(x**2 / 2 for x in row), sum(1.5 * (17 - x) ** 2 for x in row)]
            for row in self.tokens
        ]
        np.testing.assert_array_equal(actual["grad"], g)
        np.testing.assert_array_equal(actual["gradLogits"], ab)
        np.testing.assert_array_equal(
            actual["gradLengths"], list(map(len, self.tokens))
        )
        np.testing.assert_array_equal(actual["gradTokens"], np.concatenate(self.tokens))
        for name in ("grad", "gradLogits", "direction"):
            self.assertEqual(actual[name].dtype, np.float32)
        for name in ("gradLengths", "gradTokens"):
            self.assertEqual(actual[name].dtype, np.int64)
        unit = sum(row / np.hypot(*row) for row in g)
        direction = (unit / np.hypot(*unit)).astype(np.float32)
        np.testing.assert_array_equal(actual["direction"], direction)
        projections = sorted(g @ direction.astype(float))
        self.assertIsInstance(actual["sensitivity"], np.float64)
        self.assertAlmostEqual(actual["sensitivity"], sum(projections[31:33]) / 2)

    def test_shuffled_inputs_and_reversed_margin(self):
        perm = np.random.default_rng(5922).permutation(64)
        a = gradient.fit(self.net, _tok, self.texts, self.net.block, [2, 0])
        b = gradient.fit(self.net, _tok, self.texts[perm], self.net.block, [0, 2])
        np.testing.assert_array_equal(a["grad"][perm], -b["grad"])
        np.testing.assert_array_equal(a["gradLogits"][perm, ::-1], b["gradLogits"])
        np.testing.assert_array_equal(a["direction"], -b["direction"])
        self.assertEqual(a["sensitivity"], b["sensitivity"])

    def test_reject_bad_training_set_or_unfrozen_model(self):
        for texts, labels in ((self.texts[:63], [2, 0]), (self.texts, [2, 2])):
            with self.assertRaises(ValueError):
                gradient.fit(self.net, _tok, texts, self.net.block, labels)
        self.net.scale.requires_grad_(True)
        with self.assertRaises(ValueError):
            gradient.fit(self.net, _tok, self.texts, self.net.block, [2, 0])
        self.assertIsNone(self.net.scale.grad)

    def test_reject_zero_or_negative_median(self):
        for g in (
            np.zeros((64, 2)),
            np.tile([[1, 0], [-1, 0]], (32, 1)),
            np.array([[-1, 10], [-1, -10]] * 17 + [[1, 0]] * 30),
        ):
            with self.assertRaises(ValueError):
                gradient._direction(g.astype(np.float32))
