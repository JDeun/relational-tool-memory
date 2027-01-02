"""CPU tests for a gated reference vector and a single last-token edit."""

import unittest
from itertools import product

import numpy as np
import rtm_repair_memodaypairedhint_run as live
import rtm_repair_memodaythin_layer as layer
import torch
from test_repair_memodaythin_run import Fake


class Track(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, h):
        self.seen.append(h.detach().clone())
        return 2 * h


class TestEdit(unittest.TestCase):
    def setUp(self):
        self.net = Fake()
        self.model = self.net.model.language_model
        self.model.layers = [Track() for _ in range(4)]
        self.ids = [1, 7, 5, 7]
        self.bank = torch.arange(-32, 32, dtype=torch.float32).reshape(2, 32)

    def assert_clean(self):
        for block in self.model.layers:
            self.assertFalse(block._forward_pre_hooks)
            self.assertFalse(block._forward_hooks)

    def test_exact_slot_direction_depth_and_token(self):
        original = self.bank.clone()
        x = self.model.embed_tokens(torch.tensor([self.ids]))
        for slot in (0, 1):
            hidden, tokens = live.edited(self.net, self.ids, "cpu", self.bank, slot)
            self.assert_clean()
            self.assertEqual(tokens, len(self.ids))
            self.assertEqual(hidden.shape, (1, 32))
            blocks = self.model.layers
            self.assertEqual([len(b.seen) for b in blocks], [slot + 1] * 3 + [0])
            torch.testing.assert_close(blocks[0].seen[-1], x)
            torch.testing.assert_close(blocks[1].seen[-1], 2 * x)
            expected = 4 * x
            expected[:, -1] -= 0.5 * original[slot]
            torch.testing.assert_close(blocks[2].seen[-1], expected)
            torch.testing.assert_close(hidden, 2 * expected[:, -1])
            torch.testing.assert_close(self.bank, original)

    def test_inactive_address_and_zero_vector(self):
        plain, _, count = layer.early(self.net, [self.ids], "cpu")
        for slot in (0, 1):
            before, _ = live.edited(self.net, self.ids, "cpu", self.bank, slot)
            other = self.bank.clone()
            other[1 - slot] *= -100
            after, _ = live.edited(self.net, self.ids, "cpu", other, slot)
            torch.testing.assert_close(after, before)
            other[slot].zero_()
            zero, tokens = live.edited(self.net, self.ids, "cpu", other, slot)
            torch.testing.assert_close(zero, plain)
            self.assertEqual(tokens, count)
            self.assert_clean()

    def test_hooks_removed_on_model_failure(self):
        def fail(*args):
            raise RuntimeError("synthetic block failure")

        self.model.layers[2].forward = fail
        with self.assertRaisesRegex(RuntimeError, "synthetic block failure"):
            live.edited(self.net, self.ids, "cpu", self.bank, 0)
        self.assert_clean()


class TestRelation(unittest.TestCase):
    def test_both_layer_rankings_must_be_strict_for_each_language(self):
        def reader(means, coefficients):
            return layer.Reader(
                {
                    "mean": np.array(means),
                    "scale": np.ones((2, 3)),
                    "coef": np.array(coefficients),
                },
                "cpu",
            )

        heads = [
            reader([[1, -3, 6], [4, 2, -1]], [[1, 0, 0], [-1, 0, 0]]),
            reader([[9, 20, 0], [10, 40, 2]], [[0, 1, 0], [0, -1, 0]]),
        ]
        # Within each head the two absolute scores have the same sign.
        # Only their ordering should affect the gate.
        for lang, x, y in product((0, 1), (-1, 0, 1), (-1, 0, 1)):
            with self.subTest(lang=lang, mid_difference=x, final_difference=y):
                mid = torch.tensor([[10.0 + x, 8, 4], [10.0, 6, 12]])
                final = torch.tensor([[0.0, 3 + y, 2], [2.0, 3, 7]])
                gate, vector = live.relation(mid, final, heads, lang)
                self.assertEqual(gate.shape, ())
                self.assertEqual(gate.dtype, torch.bool)
                self.assertEqual(vector.dtype, torch.float32)
                enabled = x == y == (1 if lang == 0 else -1)
                self.assertEqual(gate.item(), enabled)
                expected = torch.tensor([10.0 + x / 2, 7.0, 8.0]) - heads[0].mean[lang]
                torch.testing.assert_close(
                    vector, expected if enabled else torch.zeros(3)
                )
