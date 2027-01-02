"""Exercise real address edits and response dispatch with a small CPU backbone."""

import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaythin_run as live
import torch
from test_repair_memodayplatform_text import Tokenizer


class Fake(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(
                layers=[torch.nn.Identity() for _ in range(4)],
                embed_tokens=torch.nn.Embedding.from_pretrained(torch.eye(32)),
            )
        )

    def forward(self, input_ids, **kwargs):
        h = self.model.language_model.embed_tokens(input_ids)
        for layer in self.model.language_model.layers:
            h = layer(h)
        raise AssertionError("Early exit failed")


class Trial(unittest.TestCase):
    def setUp(self):
        self.tail = SimpleNamespace(net=Fake())
        self.tok = Tokenizer()
        self.obs = {
            "questions": ["q"] * 64,
            "reports": np.tile(["pos", "neg"], (64, 4, 1)),
            "symbols": [["C", "D"]],
        }
        self.ep = {"weight": [0.75] * 64, "choice": [0] * 32 + [1] * 32}
        self.head = lambda x, lang: x @ torch.arange(32, dtype=torch.float)

    def test_rewrite(self):
        x = live.diagnostics(
            self.tail, self.tok, self.head, self.obs, self.ep, 0, "cpu"
        )
        self.assertEqual(x["diagnosticHidden"].shape, (2, 4, 2, 32))
        s = x["interventionScore"]
        np.testing.assert_array_equal(s[[0, 0]], s[[2, 3]])
        self.assertTrue(np.all(s[0] != s[1]))
        np.testing.assert_array_equal(
            x["interventionP"][:, :, 0],
            [[0.25, 0.75], [0.75, 0.25], [0.25, 0.75], [0.25, 0.75]],
        )

    def test_external_control(self):
        mem = live.layer.remember(self.tail, self.tok, self.obs, self.ep, 0, 3)
        args = (self.tail, self.tok, self.head, self.obs, 0, 0)
        with self.assertRaises(ValueError):
            live.response(*args, 3, "cpu", memory=mem, external=0.25)
        with self.assertRaises(ValueError):
            live.response(*args, 3, "cpu", external=0.25)
        a = live.response(*args, 3, "cpu", memory=mem)
        b = live.response(*args, 6, "cpu", external=0.25)
        self.assertEqual(a[:3], b[:3])
        torch.testing.assert_close(a[3], b[3])
        self.assertEqual(live.layer.experience(self.ep, 0, 5), 0.5)
        self.assertEqual(live.layer.experience(self.ep, 0, 4), 0)
