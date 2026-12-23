"""Offline synthetic checks of the block-17 Gemma hook and paired capture."""

import sys
import unittest
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayfocusgem_train as d


class GemmaManifestTest(unittest.TestCase):
    def test_registered_stage_paths_and_rejected_mismatch(self):
        for n, name in enumerate(
            ("train", "fit", "gemma", "policy", "score", "verify"), 9310
        ):
            self.assertEqual(
                d.file(n, name).name,
                f"rtm-autoresearch-{n}-prefix-repair-memodayfocusgem-{name}.json",
            )
        for n, wrong in ((9309, "verify"), (9312, "train"), (9316, "verify")):
            with self.assertRaises(ValueError):
                d.file(n, wrong)

    def test_reject_bad_checkpoint_before_loading_model(self):
        with (
            patch.object(Path, "open", return_value=BytesIO(b"changed")),
            self.assertRaisesRegex(ValueError, "config.json"),
        ):
            d._checkpoint(Path("unused"))


@unittest.skipUnless(find_spec("torch"), "Requires torch")
class GemmaCaptureTest(unittest.TestCase):
    def setUp(self):
        import torch
        from torch import nn

        class Gated(nn.Module):
            def __init__(self):
                super().__init__()
                self.act_fn = nn.GELU()
                self.gate_proj = nn.Linear(6, 10, bias=False)
                self.up_proj = nn.Linear(6, 10, bias=False)
                self.down_proj = nn.Linear(10, 6, bias=False)

            def forward(self, x):
                return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.pre_feedforward_layernorm = nn.LayerNorm(6)
                self.mlp = Gated()
                self.post_feedforward_layernorm = nn.LayerNorm(6)
                self.per_layer_input_gate = nn.Linear(6, 6)

            def forward(self, x):
                x = x + self.post_feedforward_layernorm(
                    self.mlp(self.pre_feedforward_layernorm(x))
                )
                return 2 * (x + self.per_layer_input_gate(x).sin())

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(17, 6)
                self.model = nn.Module()
                self.model.language_model = nn.Module()
                self.model.language_model.layers = nn.ModuleList(
                    [nn.Identity() for _ in range(16)] + [Block()]
                )

            def forward(self, input_ids, use_cache, logits_to_keep):
                out = self.model.language_model.layers[16](self.embedding(input_ids))
                return SimpleNamespace(logits=out[:, -logits_to_keep:])

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9310)
            self.net = Tiny().eval().requires_grad_(False)
            self.ids = torch.randint(0, 17, (16, 7))
        self.block = self.net.model.language_model.layers[16]

    def test_paired_write_matches_manual_formula_at_both_signs_and_preserves_other_tokens(
        self,
    ):
        import torch
        from rtm_repair_memodayfocuspair_train import anchors, indices
        from rtm_repair_memodaygate_layer import GateMemory

        end = torch.arange(16) % 6 + 1
        index = torch.from_numpy(d.focus.edges(926702)[:4])
        lookup, rows = indices(index), anchors(index)
        memory = GateMemory()
        bank = d.focus.experience()
        memory.update(
            torch.from_numpy(bank["left"]), torch.from_numpy(bank["right"][0])
        )
        slots = torch.arange(4).repeat_interleave(4)
        x, z = d.through(self.net, self.ids)
        torch.testing.assert_close(x, self.net.embedding(self.ids))
        block = self.block
        norm, post = block.pre_feedforward_layernorm, block.post_feedforward_layernorm
        torch.testing.assert_close(z, x + post(block.mlp(norm(x))))
        source = x[torch.arange(16), end][lookup]
        h, off, error = d.replay(block, source, z[torch.arange(16), end][lookup])
        self.assertLess(max(error), 1e-4)
        mean = source.mean(0)
        torch.testing.assert_close(off, mean + post(block.mlp(norm(mean))))
        gate = block.mlp.act_fn(block.mlp.gate_proj(norm(mean)))
        mask = torch.ones_like(self.ids, dtype=torch.bool)
        mask[rows, end[rows]] = False
        for side, sign in enumerate((1, -1)):
            tenant = (memory.relation[0, slots] != sign).long()
            with d.route(block, memory, (end, lookup, rows, slots, tenant)):
                _, actual = d.through(self.net, self.ids)
            selected = source[side]
            value = block.mlp.up_proj(norm(selected))
            expected = selected + post(block.mlp.down_proj(gate * value))
            torch.testing.assert_close(h[side], expected)
            torch.testing.assert_close(actual[rows, end[rows]], expected)
            self.assertTrue(torch.equal(actual[mask], z[mask]))
        self.assertTrue(torch.equal(d.through(self.net, self.ids)[1], z))

    def test_unbound_general_probes_and_no_leaked_hooks(self):
        def tokenizer(text, add_special_tokens):
            return SimpleNamespace(input_ids=[1, len(text) % 17, 3])

        general = d._general(self.net, tokenizer, None, "cpu")
        self.assertEqual(general.shape, (24, 3))
        np.testing.assert_array_equal(general[:, 0], 0)
        np.testing.assert_array_equal(general[:, 1], general[:, 2])
        with self.assertRaises(ValueError), d.route(self.block, None):
            pass
        for module in self.block.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_paired_capture_layout_and_repaired_source_signs(self):
        import torch

        index = d.focus.edges(926701)
        bank = d.focus.experience() | {
            "train_questions": np.arange(64).astype(str),
            "train_reports": np.arange(256).reshape(64, 4).astype(str),
            "train_index": index,
        }

        def tokenizer(text, add_special_tokens):
            report = int(text.splitlines()[1].split()[-1])
            return SimpleNamespace(input_ids=[1] * (1 + report % 3) + [report % 17])

        with (
            patch.object(d, "WIDTH", 6),
            torch.inference_mode(),
            patch("builtins.print"),
        ):
            capture = d.capture(self.net, tokenizer, bank, training=True)
        self.assertNotIn("general", capture)
        slots = np.arange(64)[:, None, None] * 4 + index.transpose(0, 2, 1)
        expected = self.net.embedding.weight.numpy()[slots.transpose(1, 0, 2) % 17]
        np.testing.assert_array_equal(capture["x"], expected)
        np.testing.assert_array_equal(
            capture["positions"], 1 + np.arange(256).reshape(64, 4) % 3
        )
        signs = capture["direction"]
        np.testing.assert_array_equal(signs[0], signs[2])
        np.testing.assert_array_equal(signs[:, 0], -signs[:, 1])
        self.assertEqual(np.count_nonzero(signs[0] != signs[1]), 64)
        self.assertLess(capture["errors"].max(), 1e-4)
        self.assertLess(capture["check"][:, 0].max(), 1e-4)
        np.testing.assert_array_equal(capture["check"][:, 1], 0)

    def test_evaluation_requires_pinned_fit_before_model_load(self):
        with (
            patch.dict(sys.modules, {"transformers": SimpleNamespace()}),
            patch.object(Path, "exists", return_value=False),
            patch.object(d, "read", side_effect=ValueError("Unpinned fit")) as read,
            patch.object(d, "_load") as load,
            self.assertRaisesRegex(ValueError, "Unpinned fit"),
        ):
            d.main(Path("unused"), Path("unused"), training=False)
        read.assert_called_once_with(9311)
        load.assert_not_called()
