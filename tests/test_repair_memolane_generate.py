"""Synthetic batched generation and full-prefix replay checks."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from rtm_repair_memolane_generate import decode
from torch import nn


class Tokenizer:
    eos_token_id = 0
    pieces = ("<eos>", " amber", "}}", "}!.\n", "<note>", "}}}  ", "x", "y")

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("Unexpected text cleanup")
        return "".join(self.pieces[i] for i in ids)


class ScriptedNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Identity()
        self.prefixes = []
        self.script = torch.tensor(
            [
                [0, 7, 7, 7],
                [1, 2, 3, 7],
                [4, 0, 7, 7],
                [6, 7, 7, 7],
                [5, 7, 7, 7],
            ]
        )

    def forward(self, *, input_ids, use_cache, logits_to_keep):
        if use_cache or logits_to_keep != 1:
            raise AssertionError("Expected a full uncached forward")
        self.prefixes.append(input_ids.clone())
        residual = self.block(input_ids[..., None].float())
        index = residual[:, 0, 0].long()
        token = self.script[index, input_ids.shape[1] - 2]
        scores = torch.full((len(token), 8), -0.5, dtype=torch.float16)
        scores.scatter_(1, token[:, None], 2.5)
        return SimpleNamespace(logits=scores[:, None, :])


class Generation(unittest.TestCase):
    def setUp(self):
        self.net = ScriptedNet()
        self.tok = Tokenizer()

    def test_independent_stopping(self):
        x = torch.tensor([[0, 6], [1, 6], [2, 6], [3, 6], [4, 6]])
        out = decode(self.net, self.tok, x, limit=4)
        np.testing.assert_array_equal(
            out["generated"],
            [
                [0, -1, -1, -1],
                [1, 2, 3, -1],
                [4, 0, -1, -1],
                [6, 7, 7, 7],
                [5, -1, -1, -1],
            ],
        )
        np.testing.assert_array_equal(out["length"], [1, 3, 2, 4, 1])
        np.testing.assert_array_equal(out["first"], [0, 1, 4, 6, 5])
        np.testing.assert_array_equal(
            out["suffix"], ["", " amber}}}!.\n", "<note>", "xyyy", "}}}  "]
        )
        expected = np.full((5, 8), -0.5, dtype=np.float32)
        expected[np.arange(5), [0, 1, 4, 6, 5]] = 2.5
        np.testing.assert_array_equal(out["logits"], expected)
        self.assertEqual(out["logits"].dtype, np.float32)
        self.assertEqual(out["suffix"].dtype.kind, "U")
        for key in ("first", "generated", "length"):
            self.assertEqual(out[key].dtype, np.int64)

    def test_replacement_reapplied_until_all_rows_finish(self):
        x = torch.tensor([[0, 6], [3, 6]])
        positions = torch.tensor([[0], [0]])
        values = torch.tensor([[[1.0]], [[2.0]]])
        out = decode(self.net, self.tok, x, self.net.block, positions, values)
        np.testing.assert_array_equal(out["length"], [3, 2])
        np.testing.assert_array_equal(out["suffix"], [" amber}}}!.\n", "<note>"])
        self.assertEqual(out["generated"].shape, (2, 20))
        self.assertTrue((out["generated"][:, 3:] == -1).all())
        self.assertEqual(len(self.net.prefixes), 3)
        for step, prefix in enumerate(self.net.prefixes):
            expected = torch.tensor([[0, 6, 1, 2], [3, 6, 4, 0]])[:, : 2 + step]
            torch.testing.assert_close(prefix, expected)
        torch.testing.assert_close(x, torch.tensor([[0, 6], [3, 6]]))
        self.assertFalse(self.net.block._forward_pre_hooks)

    def test_limit_and_input_validation(self):
        x = torch.tensor([[1, 6]])
        out = decode(self.net, self.tok, x, limit=1)
        np.testing.assert_array_equal(out["suffix"], [" amber"])
        np.testing.assert_array_equal(out["generated"], [[1]])
        for bad in (x.int(), x[0], x[:0], x[:, :0]):
            with self.assertRaises(ValueError):
                decode(self.net, self.tok, bad)
        for limit in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                decode(self.net, self.tok, x, limit=limit)
