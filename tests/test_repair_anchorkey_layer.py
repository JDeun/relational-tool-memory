"""Synthetic content-key and paired correction checks, without model weights."""

import unittest
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_anchorkey_layer as layer
import rtm_repair_anchorkey_run as app
import torch
from torch import nn


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity() for _ in range(4)])
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(
                layers=self.layers, first_kv_shared_layer_idx=1
            )
        )

    def forward(self, input_ids, logits_to_keep, **kwargs):
        x = torch.nn.functional.one_hot(input_ids, 10).float()
        for i, block in enumerate(self.layers):
            if i == 1 and isinstance(logits_to_keep, int):
                x = x[:, -1:]
            x = block(x)
        # Different positions contribute different amounts to the final scores.
        return SimpleNamespace(logits=x.cumsum(1).cumsum(1))


class Tokenizer:
    bos_token_id = 0

    def __call__(self, p, **kwargs):
        ids = [0, 2, 3, 4, 5] if p == "q" else [0] + [int(p) + 2] * (int(p) % 2 + 1)
        return SimpleNamespace(input_ids=torch.tensor([ids]))


class ArchiveTest(unittest.TestCase):
    def test_projection(self):
        eye = torch.eye(10)
        common = torch.arange(10).float()
        means = eye[2:] + common + torch.arange(8)[:, None] * eye[1]
        keys = layer.project(means, eye[:2])
        expected = eye[2:] - eye[2:].mean(0)
        torch.testing.assert_close(keys, torch.nn.functional.normalize(expected, dim=1))
        with self.assertRaises(ValueError):
            layer.project(eye[2:] * 0, eye[:2])
        with self.assertRaises(ValueError):
            layer.project(means[:7], eye[:2])

    def test_components(self):
        adapter = app.before.StatusAdapter(np.eye(10)[:2], 0.05)
        m = layer.KeyMemory(adapter.unit, torch.eye(10)[2:])
        m.load([[1, 1, -1], [-1, -1, -1]])
        with self.assertRaises(ValueError):
            m.bind([[2, 2], [0, 1]])
        with self.assertRaises(ValueError):
            m.bind([[1, 0], [1, 8]])
        m.bind([[1, 0], [0, 1]])
        full, swap, plain, key, blank = (m([0, 1], adapter, k) for k in layer.MODES)
        torch.testing.assert_close(full, plain + key)
        torch.testing.assert_close(swap, plain + key.flip(0))
        self.assertEqual(blank.count_nonzero(), 0)
        self.assertEqual(key[:, 2].count_nonzero(), 0)
        torch.testing.assert_close(
            plain[:, :2], adapter(torch.tensor([[1, -1], [-1, 1]]))
        )
        torch.testing.assert_close(plain[0, 2], -plain[1, 2])
        torch.testing.assert_close(key[:, :2] @ m.axes.T, torch.zeros(2, 2, 2))

    def test_measure(self):
        net = Tiny()
        data = {
            "archive": np.arange(8).astype(str),
            "pair": np.tile(np.array([[0, 1], [5, 2]]), (32, 1)),
            "prompt": np.full((64, 2), "q"),
            "receipt": np.tile(np.array([-1, 1]), (64, 2, 1)),
        }
        adapter = app.before.StatusAdapter(np.eye(10)[:2], 0.01)

        def positions(tok, prompts, tokens):
            return torch.tensor([1, 2, 3]).repeat(len(prompts), 1)

        with (
            patch.object(app.before.prev.base, "block", return_value=0),
            patch.object(app.source, "positions", side_effect=positions),
            patch("builtins.print"),
        ):
            out = app.measure(
                net, Tokenizer(), [2, 1], data, "cpu", adapter, perf_counter()
            )
        np.testing.assert_array_equal(out["means"], np.eye(10)[2:])
        np.testing.assert_array_equal(out["archiveTokens"], np.tile([2, 3], 4))
        np.testing.assert_array_equal(out["promptTokens"], np.full(128, 5))
        self.assertTrue(all(not b._forward_pre_hooks for b in net.modules()))
        np.testing.assert_allclose(
            out["fullStatusChange"], np.hypot(0.08, 0.01), atol=1e-6
        )
        np.testing.assert_allclose(out["fullChange"], 0.08, atol=1e-6)
        np.testing.assert_array_equal(out["blankStatusChange"], np.zeros((128, 2)))
        np.testing.assert_array_equal(out["keyOnlyChange"], np.zeros(128))
        ids = layer.displayed(data["pair"])
        np.testing.assert_array_equal(
            out["physicalKey"], np.stack([ids, ids[:, ::-1], ids, ids])
        )
        i = np.arange(64)
        first = i * 16 + i % 8
        ix = np.column_stack([first, first ^ 14]).ravel()
        for step, mode in enumerate(("full", "swap", "full", "full")):
            idx = ix ^ int(step == 2)
            np.testing.assert_array_equal(out["physicalState"][step], app.rows(64)[idx])
            for k in ("Plane", "Logits", "StatusChange", "Change"):
                np.testing.assert_array_equal(
                    out["physical" + k][step], out[mode + k][idx]
                )
        self.assertFalse(
            np.array_equal(out["physicalLogits"][0], out["physicalLogits"][1])
        )
        self.assertFalse(
            np.array_equal(out["physicalPlane"][0], out["physicalPlane"][2])
        )
