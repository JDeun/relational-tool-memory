"""Synthetic CPU checks of compact offsets and the late residual hook."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaypacked_layer as packed
import torch
from rtm_repair_memodaythin_layer import Reader
from torch import nn

close = torch.testing.assert_close


def fixture():
    head = Reader(
        {
            "mean": [[3, 1, 4], [-1, 1, 0]],
            "scale": [[4, 2, 1], [1, 2, 3]],
            "coef": [[1, 0, 0], [0, -2, 1]],
        },
        "cpu",
    )
    scores = torch.tensor([[2.0, 0], [3.0, 1]]).repeat(64, 1, 1)
    scores[:, 1] += torch.arange(64)[:, None] / 8
    scores[0, 0] = 0
    scores[1, 1] = torch.tensor([-1.0, 1])
    scores[2, 0] = torch.tensor([-2.0, -1])
    scores[3, 1] = -2
    return head, scores


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []
        self.fail = False

    def forward(self, hidden_states):
        self.inputs.append(hidden_states.clone())
        if self.fail and len(self.inputs) == 2:
            raise RuntimeError("Interrupted forward")
        return hidden_states


class Net(nn.Module):
    def __init__(self, keyword=False):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(Block() for _ in range(8))
        self.keyword = keyword

    def forward(self, input_ids, use_cache, logits_to_keep):
        if use_cache or logits_to_keep != 1 or input_ids.shape != (1, 3):
            raise ValueError("Unexpected generation arguments")
        h = torch.tensor([[[2.0, 3, 4], [4, 5, 6], [1, 0.5, -1]]])
        for block in self.model.language_model.layers:
            h = block(hidden_states=h) if self.keyword else block(h)
        return SimpleNamespace(logits=h[:, -1:])


def tokenize(question, add_special_tokens):
    if not add_special_tokens:
        raise ValueError("Missing special tokens")
    return SimpleNamespace(input_ids=[4, 1, 0])


class PackedLayerTest(unittest.TestCase):
    def test_gate_and_language_axes(self):
        head, scores = fixture()
        axis = packed.Offset(head, scores.requires_grad_())
        self.assertEqual(set(dict(axis.named_buffers())), {"gate", "shift", "unit"})
        self.assertEqual(axis.state_dict(), {})
        self.assertFalse(any(b.requires_grad for b in axis.buffers()))
        close(axis.gate, torch.arange(64) >= 4)
        close(axis.shift[:4], torch.zeros(4))
        close(axis.shift[4:], -1 - torch.arange(4, 64) / 16)
        close(axis.unit, torch.tensor([[4.0, 0, 0], [0, -0.8, 0.6]]))
        x = torch.tensor([1.0, 2.0, -2.0])
        for i in (0, 1, 2, 3, 4, 5, np.int64(63)):
            lang = i % 2
            y = axis(x, i)
            close(head(y, lang) - head(x, lang), axis.shift[i])
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                output = axis(x.to(dtype), i)
                self.assertEqual(output.dtype, dtype)
                close(output, y.to(dtype), rtol=0, atol=0)
        close(x, torch.tensor([1.0, 2, -2]))

    def test_snapshots_zero_norm_and_bad_shapes(self):
        head, scores = fixture()
        axis = packed.Offset(head, scores)
        head.coef.zero_()
        scores.zero_()
        self.assertEqual(axis.unit[0, 0].item(), 4.0)
        self.assertLess(axis.shift[4].item(), 0)
        empty = packed.Offset(head, scores)
        close(empty.unit, torch.zeros_like(empty.unit))
        for score in (scores[1:], scores[:, 0], scores.double()):
            with self.assertRaises(ValueError):
                packed.Offset(head, score)
        for i in (True, -1, 64, 3.0):
            with self.assertRaises(ValueError):
                axis(torch.ones(3), i)
        for x in (torch.ones(2), torch.ones(1, 3), torch.arange(3)):
            with self.assertRaises(ValueError):
                axis(x, 3)
        head.scale = head.scale[:, :2]
        with self.assertRaises(ValueError):
            packed.Offset(head, scores)

    def test_general_preserves_closed_gates_and_hook_position(self):
        axis = packed.Offset(*fixture())
        for keyword in (False, True):
            net = Net(keyword)
            observed = packed.general(net, tokenize, axis, "cpu")
            self.assertEqual(observed.shape, (24, 4))
            self.assertEqual(observed.dtype, np.float64)
            blocks = net.model.language_model.layers
            self.assertFalse(blocks[5]._forward_pre_hooks)
            for j in range(24):
                slot = 2 * (j % 12) + int(j < 12)
                before, edited, after = blocks[5].inputs[3 * j : 3 * j + 3]
                close(blocks[4].inputs[3 * j + 1], before)
                close(after, before)
                close(edited[:, :-1], before[:, :-1])
                row = axis(before[0, -1], slot)
                close(edited[0, -1], row)
                p = before[0, -1].double().softmax(dim=-1)
                q = row.double().softmax(dim=-1)
                kl = (p * (p / q).log()).sum().item()
                np.testing.assert_allclose(
                    observed[j], [0, kl, p.argmax(), q.argmax()], atol=1e-14
                )
                self.assertEqual(observed[j, 1] == 0, slot < 4)

    def test_hook_removed_after_exception(self):
        net = Net()
        block = net.model.language_model.layers[5]
        block.fail = True
        with self.assertRaisesRegex(RuntimeError, "Interrupted"):
            packed.general(net, tokenize, packed.Offset(*fixture()), "cpu")
        self.assertFalse(block._forward_pre_hooks)

    def test_edits_do_not_read_scalars_to_host(self):
        head, scores = fixture()
        with patch.object(
            torch.Tensor, "item", side_effect=AssertionError("Host sync")
        ):
            axis = packed.Offset(head, scores)
            output = axis(torch.ones(3), 4)
        close(output, torch.tensor([-4.0, 1, 1]))
