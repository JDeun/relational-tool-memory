import unittest
from unittest.mock import patch

import numpy as np
import rtm_kv_trial as t
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3DecoderLayer


class Toy:
    def encode(self, s, add_special_tokens):
        return [ord(x) for x in s] if len(s) < 30 else [1, 2, 3, 4]


class Pipeline(unittest.TestCase):
    def test_mock_end_to_end(self):
        torch.manual_seed(507109903)
        c = Qwen3Config(
            hidden_size=16,
            num_attention_heads=2,
            head_dim=8,
            num_key_value_heads=1,
            intermediate_size=32,
            num_hidden_layers=3,
            rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
        )
        c._attn_implementation = "sdpa"
        tensors = {
            "output.weight": torch.randn(128, 16),
            "output_norm.weight": torch.ones(16),
            "token_embd.weight": torch.randn(128, 16),
        }

        def getter(c, t, i):
            return Qwen3DecoderLayer(c, i).eval()

        def read(a, idx=None):
            return a if idx is None else a[idx]

        with (
            patch.object(t, "block", getter),
            patch.object(t.net, "weight", read),
            patch.object(torch, "set_num_interop_threads"),
        ):
            result = t.trial("06", (c, Toy(), tensors))
        self.assertLess(np.max(result["exact_error"]), 1e-5)
        self.assertLess(np.max(result["hf_error"]), 1e-5)
        self.assertEqual(len(result["rows"]), 32)
        self.assertTrue(
            all(
                r["predictions"]["full"] == r["predictions"]["prefix"]
                for r in result["rows"]
            )
        )
        for row in result["rows"]:
            if row["edit"]:
                self.assertEqual(set(row["route"]), set(t.SPARSE))
                self.assertLess(row["patch"]["linked"], row["patch"]["prefix"])
                self.assertLess(row["first"]["suffix_kv_error"], 1e-5)
                self.assertGreater(row["first"]["attention_change"], 0)
                self.assertLess(row["logit_error"], 1e-5)
            else:
                self.assertFalse(row["route"])
        for row in result["length"]:
            self.assertNotEqual(row["old_n"], row["n"])
            self.assertEqual(row["predictions"]["linked"], row["predictions"]["full"])

    def test_fit_depends_on_past(self):
        x = np.array([[i + 1, 2, 0.2, 0.8, 1, i % 2] for i in range(12)], float)
        c = t.router.fit(x, x[:, 0])
        self.assertTrue(np.allclose(t.router.score(x, c), t.router.equivalent(x, c)))
