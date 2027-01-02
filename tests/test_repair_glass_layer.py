"""Exercise separated evidence, write removal and live edits without weights."""

import unittest
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_repair_glass_layer as layer
import rtm_repair_glass_run as app
import torch
from test_repair_anchorkey_layer import Tiny, Tokenizer


class GlassLayer(unittest.TestCase):
    def test_seed_and_projection(self):
        original = torch.eye(10)[:2]
        fresh = layer.split_axes(original)
        random = np.random.default_rng(698807).standard_normal((2, 10))
        gram = np.vstack([original.numpy(), random])
        basis, _ = np.linalg.qr(gram.T)
        aligned = basis.T * np.sign((basis.T * gram).sum(1))[:, None]
        np.testing.assert_allclose(aligned[2:], fresh.numpy(), rtol=0, atol=1e-7)
        self.assertEqual(fresh.dtype, torch.float32)
        self.assertTrue(torch.equal(fresh, layer.split_axes(original)))
        for malformed in (torch.eye(3)[:2], torch.eye(8)[:3], torch.zeros(2, 8)):
            with self.assertRaises(ValueError):
                layer.split_axes(malformed)

    def test_same_strength_and_separate_signals(self):
        adapter = app.before.StatusAdapter(np.eye(10)[:2], 0.05)
        separate = layer.GlassMemory(adapter.unit, split=True)
        original = layer.GlassMemory(adapter.unit, split=False)
        rows = app.rows(1)
        separate.load(rows)
        original.load(rows)
        idx = np.arange(len(rows))
        full = separate(idx, adapter, "split")
        shared = original(idx, adapter, "shared")
        status = separate(idx, adapter, "status")
        signal = separate(idx, adapter, "signal")
        torch.testing.assert_close(full, status + signal)
        torch.testing.assert_close(full[:, :2], shared[:, :2])
        torch.testing.assert_close(signal[:, :2], torch.zeros_like(full[:, :2]))
        torch.testing.assert_close(status[:, 2], torch.zeros_like(full[:, 2]))
        self.assertEqual(separate(idx, adapter, "blank").count_nonzero(), 0)
        with self.assertRaises(ValueError):
            separate(idx, adapter, "shared")
        with self.assertRaises(ValueError):
            original(idx, adapter, "split")
        d, u, z = rows.T
        for result, memory in ((full, separate), (shared, original)):
            np.testing.assert_allclose(result.norm(dim=-1)[:, 2], 0.08, atol=1e-7)
            np.testing.assert_allclose(result[:, :2, 1], np.stack([d, -d], 1) * 0.05)
            np.testing.assert_allclose(
                result[:, 2] @ memory.axes.T,
                np.column_stack([u, u * z]) * (0.08 / np.sqrt(2)),
                atol=1e-7,
            )

    def test_live_correction(self):
        net = Tiny()
        data = {
            "prompt": np.full((64, 2), "q"),
            "route": np.tile(["0", "1"], (64, 1)),
            "receipt": np.tile(np.array([-1, 1]), (64, 2, 1)),
        }
        adapter = app.before.StatusAdapter(np.eye(10)[:2], 0.01)

        def positions(tok, prompts, tokens):
            return torch.tensor([1, 2, 3]).repeat(len(prompts), 1)

        with (
            patch.object(app.before.prev.base, "block", return_value=0),
            patch.object(app.runner.source, "positions", side_effect=positions),
            patch("builtins.print"),
        ):
            out = app.measure(
                net, Tokenizer(), [2, 1], data, "cpu", adapter, perf_counter()
            )
        for mode in layer.MODES:
            n = {"status": 256, "blank": 128}.get(mode, 1024)
            self.assertEqual(out[mode + "Logits"].shape, (n, 2))
            self.assertEqual(out[mode + "Plane"].shape, (n, 2))
            status = 0 if mode in ("signal", "blank") else 0.01
            request = 0 if mode in ("status", "blank") else 0.08
            np.testing.assert_allclose(out[mode + "StatusChange"], status, atol=1e-6)
            np.testing.assert_allclose(out[mode + "Change"], request, atol=1e-6)
        np.testing.assert_array_equal(out["promptTokens"], np.full(128, 5))
        np.testing.assert_array_equal(out["routeTokens"], np.tile([2, 3], 64))
        self.assertEqual(out["routeLogits"].shape, (128, 2))
        self.assertTrue(all(not b._forward_pre_hooks for b in net.modules()))
        i = np.arange(64)
        first = i * 16 + i % 8
        ix = np.column_stack([first, first ^ 14]).ravel()
        for step in range(3):
            idx = ix ^ int(step == 1)
            np.testing.assert_array_equal(out["physicalState"][step], app.rows(64)[idx])
            for k in ("Plane", "Logits", "StatusChange", "Change"):
                np.testing.assert_array_equal(
                    out["physical" + k][step], out["split" + k][idx]
                )
        self.assertFalse(
            np.array_equal(out["physicalPlane"][0], out["physicalPlane"][1])
        )
