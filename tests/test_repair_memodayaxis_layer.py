"""Synthetic bilingual reference pairs and full-vocabulary residual hooks."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from rtm_repair_memodayaxis_layer import Axis, general
from rtm_repair_memodaythin_layer import Reader
from rtm_repair_replica_general import GENERAL
from torch import nn

close = torch.testing.assert_close


def fixture(enabled=True):
    head = Reader(
        {
            "mean": [[0, 0, 0], [1, -1, 0]],
            "scale": [[2, 1, 4], [1, 2, 1]],
            "coef": [[0, 1, 0], [0, -2, 0]],
        },
        "cpu",
    )
    languages = torch.arange(64) % 2
    z = torch.zeros(64, 2, 3)
    z[:, :, 0] = torch.tensor([1, -1]) * (1 + torch.arange(64)[:, None] / 64)
    z[32:, :, 0].neg_()
    z[:, :, 2] = 0.25
    refs = {
        "mid": head.mean[languages, None] + head.scale[languages, None] * z,
        "gate": torch.full((64,), enabled),
    }
    return head, refs


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.fail = False

    def forward(self, hidden_states):
        self.calls.append(hidden_states.clone())
        if self.fail and len(self.calls) == 2:
            raise RuntimeError("Forced failure")
        return hidden_states


class Net(nn.Module):
    def __init__(self, keyword):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(Block() for _ in range(4))
        self.keyword = keyword

    def forward(self, input_ids, use_cache, logits_to_keep):
        if use_cache or logits_to_keep != 1 or input_ids.shape != (1, 3):
            raise ValueError("Unexpected generation options")
        h = torch.tensor([[[1.0, 0, 1], [2, 0, 2], [0.5, 0.125, 0]]])
        for block in self.model.language_model.layers:
            h = block(hidden_states=h) if self.keyword else block(h)
        return SimpleNamespace(logits=h[:, -1:])


class AxisLayerTest(unittest.TestCase):
    def test_reference_write_and_same_readout_controls(self):
        head, refs = fixture()
        axis = Axis(head, refs)
        self.assertEqual(axis.state_dict(), {})
        self.assertEqual(axis.direction.shape, (64, 3))
        close(axis.center[1], torch.tensor([0.0, 0, 0.25]))
        x = torch.tensor([1.0, 0.25, 1])
        before = x.clone()
        for dtype in (torch.float32, torch.bfloat16):
            row = x.to(dtype)
            edit, s, delta, q = axis(row, 0, "internal")
            self.assertEqual(edit.dtype, dtype)
            close(s, head(row[None].float(), 0)[0], atol=0, rtol=0)
            close(q, torch.tensor(0.5 / 1.000001))
            close(delta, (q - s) / 2)
            close(edit, torch.tensor([1, 0.25 + delta, 1], dtype=dtype))
            for mode in ("plain", "external", "late", "erased"):
                unedited, *stats = axis(row, 0, mode)
                close(unedited, row)
                close(stats, [s, delta, q], rtol=0, atol=0)
        close(x, before)
        edit, s, delta, _ = axis(x, 1, "internal")
        close(s, head(x[None], 1)[0], rtol=0, atol=0)
        close(head(edit[None], 1)[0], s + delta)

    def test_swap_reversal_and_restore(self):
        head, refs = fixture()
        axis = Axis(head, refs)
        x = torch.tensor([8.0, 0.0, 1.0])
        initial = axis(x, 0, "internal")
        self.assertEqual(initial[3].item(), 1)
        close(axis(x, 0, "swapped"), axis(x, 32, "internal"))
        axis.direction[0].neg_()
        self.assertEqual(axis(x, 0, "internal")[3].item(), -1)
        self.assertEqual(axis(x, 32, "swapped")[3].item(), -1)
        axis.direction[0].neg_()
        close(axis(x, 0, "internal"), initial, rtol=0, atol=0)
        axis.gate[32] = False
        y, _, delta, q = axis(x, 0, "swapped")
        close(y, x)
        self.assertEqual(delta.item(), 0)
        self.assertEqual(q.item(), -1)
        close(axis(x, 0, "internal"), initial)

    def test_zero_norm_and_invalid_inputs(self):
        head, refs = fixture()
        refs["mid"].zero_()
        head.coef.zero_()
        axis = Axis(head, refs)
        x = torch.ones(3)
        edit, s, delta, q = axis(x, 1, "internal")
        close(edit, x)
        close(torch.stack((s, delta, q)), torch.zeros(3))
        for idx, mode in ((64, "plain"), (-1, "internal"), (1, "unknown")):
            with self.assertRaises(ValueError):
                axis(x, idx, mode)

    def test_general_forces_unrelated_memory_and_restores(self):
        head, refs = fixture(False)
        axis = Axis(head, refs)
        forced = Axis(head, {**refs, "gate": ~refs["gate"]})
        for keyword in (True, False):
            net = Net(keyword)
            questions = []

            def tok(question, add_special_tokens, questions=questions):
                self.assertTrue(add_special_tokens)
                questions.append(question)
                return SimpleNamespace(input_ids=[1, 2, 3])

            measures = general(net, tok, axis, "cpu")
            self.assertEqual(questions, [r[0] for r in GENERAL])
            self.assertEqual(measures.shape, (24, 4))
            self.assertEqual(measures.dtype, np.float64)
            blocks = net.model.language_model.layers
            self.assertTrue(all(len(block.calls) == 72 for block in blocks))
            self.assertFalse(bool(blocks[2]._forward_pre_hooks))
            self.assertFalse(axis.gate.any().item())
            for j in range(24):
                original, edited, restored = blocks[2].calls[3 * j : 3 * j + 3]
                close(original, restored)
                close(edited[:, :-1], original[:, :-1])
                slot = 2 * (j % 12) + int(j < 12)
                expected = forced(original[0, -1], slot, "internal")[0]
                close(edited[0, -1], expected, rtol=0, atol=0)
                p = original[0, -1].double().softmax(-1)
                q = expected.double().softmax(-1)
                kl = (p * (p / q).log()).sum().item()
                np.testing.assert_allclose(
                    measures[j], [0, kl, p.argmax(), q.argmax()], atol=1e-14
                )
            self.assertTrue((measures[:, 1] > 0).all())

    def test_hook_removed_when_backbone_raises(self):
        net = Net(False)
        block = net.model.language_model.layers[2]
        block.fail = True
        with self.assertRaisesRegex(RuntimeError, "Forced failure"):
            general(
                net,
                lambda *a, **kw: SimpleNamespace(input_ids=[1, 2, 3]),
                Axis(*fixture()),
                "cpu",
            )
        self.assertFalse(bool(block._forward_pre_hooks))
