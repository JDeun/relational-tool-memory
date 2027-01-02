import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memolive_infer as m
import torch
from rtm_repair_memolive_export import ROOT, build
from rtm_repair_memolive_run import tokens
from test_repair_apimemo_run import Chars
from test_repair_memolearn_tail import Network, Qwen35
from test_repair_memolive_layer import weights


class Inference(unittest.TestCase):
    def test_materialize(self):
        d = m.src.io.load(m.src.DEST, m.src.PINS[7459])
        texts = tokens(Chars(), d)
        for text, (i, l, r) in zip(texts, d["rows"], strict=True):
            past, probe, (x, a, b) = d["runs"][i]
            q = (x, b, a) if r else (x, a, b)
            self.assertEqual(
                m.prompt(Chars(), past[0], probe[0], q, ("en", "ko")[l]), text
            )

    def test_saved(self):
        for name, count in [("gemma", 47392), ("qwen", 39200)]:
            info, weights = build(name)
            with patch.object(m.src.io, "load", wraps=m.src.io.load) as read:
                mod = m.load_adapter(name, "cpu")
                read.assert_called_once_with(ROOT / (name + ".json"), m._DIGEST[name])
            for k, t in mod.adapter.state_dict().items():
                np.testing.assert_array_equal(t.numpy(), weights[k.replace(".", "_")])
            self.assertEqual(mod.info["params"], count)
            self.assertEqual(mod.info["revision"], info["revision"])
            self.assertEqual(sum(p.numel() for p in mod.parameters()), count)
            self.assertFalse(any(p.requires_grad for p in mod.parameters()))

    def test_labels_and_exclusion(self):
        torch.manual_seed(45)
        net = Network(Qwen35()).eval()
        net.embedding = torch.nn.Embedding(65536, 5)
        net.lm_head = torch.nn.Linear(5, 128)
        live = m.Live(weights(), "cpu")

        def call(x, a, b):
            return m.predict(
                net,
                Chars(),
                live,
                past=("(3,)", x),
                probe=("(4,)", "-4"),
                query=("(6,)", a, b),
                language="en",
                ignore_past=True,
            )

        answer, gap = call("3", "6", "-6")
        other, rg = call("-3", "-6", "6")
        self.assertEqual(answer, other)
        self.assertAlmostEqual(gap, -rg, places=6)
        self.assertEqual(call("3", "6", "-6"), call("-3", "6", "-6"))
        with self.assertRaises(ValueError):
            call("3", "6", "6")
