"""Synthetic checks for residual attention and exact blinded prompt joins."""

import math
import unittest

import numpy as np
import rtm_identifier_data as data
import rtm_prefix_attention as attention
import torch


class PrefixAttention(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(5865)
        self.h = torch.randn(2, 4, 7, generator=rng)
        self.k = torch.randn(2, 2, 7, generator=rng)
        self.v = torch.randn(7, generator=rng)
        self.mask = torch.tensor(
            [[True, False, True, True], [False, True, True, False]]
        )

    def read(self, keys, value=None):
        return attention.apply_memory(
            self.h, keys, self.v if value is None else value, self.mask
        )

    def test_known_direction_and_size(self):
        h = torch.tensor([[[3.0, 0, 0, 0]]])
        k = torch.stack((h[:, 0], -h[:, 0]), dim=1)
        v = torch.tensor([0.0, 9, 0, 0])
        out, m = attention.apply_memory(h, k, v, torch.tensor([[True]]))
        self.assertAlmostEqual(m.item(), math.tanh(2), places=6)
        expected = torch.tensor([[[3.0, 0.15 * math.tanh(2), 0, 0]]])
        torch.testing.assert_close(out, expected)

    def test_swap_bound_and_mask(self):
        h = self.h.clone()
        out, m = self.read(self.k)
        reverse, other = self.read(self.k.flip(1))
        torch.testing.assert_close(m, -other)
        torch.testing.assert_close(out - h, h - reverse)
        self.assertTrue(torch.equal(out[~self.mask], h[~self.mask]))
        self.assertTrue(torch.equal(h, self.h))
        self.assertFalse(m[~self.mask].any())
        self.assertTrue(((out - h).norm(dim=-1) <= 0.05 * h.norm(dim=-1) + 1e-6).all())

    def test_rescaling_and_identical_keys(self):
        out, m = self.read(self.k)
        scaled = self.k * torch.tensor([0.125, 7.0])[None, :, None]
        edited, other = self.read(scaled, self.v * 3)
        torch.testing.assert_close(other, m)
        torch.testing.assert_close(edited, out)
        self.h *= 5
        edited, other = self.read(self.k)
        torch.testing.assert_close(other, m)
        torch.testing.assert_close(edited, out * 5)
        same, zero = self.read(self.k[:, :1].expand_as(self.k))
        self.assertFalse(zero.any())
        self.assertTrue(torch.equal(same, self.h))

    def test_dtype_and_invalid_mask(self):
        self.h = self.h.bfloat16()
        out, margin = self.read(self.k)
        self.assertEqual(out.dtype, self.h.dtype)
        self.assertEqual(margin.dtype, torch.float32)
        self.mask = self.mask.float()
        with self.assertRaises(ValueError):
            self.read(self.k)


def fixture():
    messages = np.array([[f"a{i}\nB. {i}?", f"b{i}[]\\\nAnswer:"] for i in range(28)])
    notes = np.array([f"note {i}." for i in range(112)]).reshape(28, 2, 2)
    return data.pack(messages, notes), messages, notes


class PrefixLinks(unittest.TestCase):
    def test_both_orders_with_embedded_delimiters(self):
        batch, messages, notes = fixture()
        batch["ids"] = batch["ids"][:, [0, 2, 1]]
        batch["direct"] = batch["direct"][::-1]
        pairs, prefixes = attention.links(batch)
        self.assertEqual(pairs.shape, (224, 2))
        self.assertEqual(pairs.dtype, np.int64)
        self.assertEqual(prefixes.shape, (224,))
        expected = {}
        for (a, b), group in zip(messages, notes, strict=True):
            for note in group.flat:
                for x, y in ((a, b), (b, a)):
                    expected[data.old.question(note, x, y)] = (
                        data.old.isolate(x),
                        data.old.isolate(y),
                        f"Problem: {note}\n",
                    )
        for prompt, pair, prefix in zip(batch["direct"], pairs, prefixes, strict=True):
            self.assertEqual((*batch["records"][pair], prefix), expected[prompt])

    def test_inconsistent_text_rejected(self):
        for field in ("prompts", "direct", "records"):
            batch, _, _ = fixture()
            batch[field][0] = "wrong"
            with self.assertRaises(ValueError):
                attention.links(batch)
