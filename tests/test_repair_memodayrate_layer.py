"""CPU checks of padded, mixed-language batches and per-row stopping."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from rtm_repair_memodaypacked_layer import Offset
from rtm_repair_memodayrate_layer import infer
from rtm_repair_memodaythin_layer import Reader
from torch import nn


def tokenize(text, add_special_tokens):
    if not add_special_tokens:
        raise ValueError("Expected a complete report prompt")
    report = text.splitlines()[0].split(": ")[1]
    return SimpleNamespace(input_ids=[int(x) for x in report.split()])


class Block(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale
        self.seen = None

    def forward(self, hidden_states):
        self.seen = hidden_states.clone()
        return hidden_states * self.scale


class Net(nn.Module):
    def __init__(self, n, keyword):
        super().__init__()
        self.keyword = keyword
        self.last = 3 * n // 4 - 1
        self.blocks = nn.ModuleList(Block(2 if i == self.last else 1) for i in range(n))
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=self.blocks))

    def forward(self, input_ids, use_cache, logits_to_keep):
        # Identical IDs on right padding must still have distinct hidden states.
        pos = torch.arange(1, 1 + input_ids.shape[1])
        h = ((input_ids + pos) / 4).unsqueeze(-1)
        for block in self.blocks:
            h = block(hidden_states=h) if self.keyword else block(h)


class RateLayerTest(unittest.TestCase):
    def setUp(self):
        head = Reader(
            {"mean": [[0], [0]], "scale": [[1], [1]], "coef": [[1], [-1]]},
            "cpu",
        )
        self.heads = [head, head]
        scores = torch.tensor([[2.0, 0], [3.0, 1]]).repeat(64, 1, 1)
        scores[3, 0] = 0
        self.bank = Offset(head, scores)
        reports = np.full((64, 4, 2), "9", dtype="U12")
        reports[0, 1, 1] = "1 1"
        reports[1, 2, 1] = "1 3 4"
        reports[2, 3, 0] = "1"
        reports[3, 0, 0] = "1 1 1 1"
        self.obs = {"questions": ["?"] * 64, "reports": reports}
        self.p = np.full(64, 0.8)
        self.p[:4] = [0.6, 0.7, 0.4, 0.5 + 5e-13]
        self.indices = [(0, 1), (1, 2), (2, 3), (3, 0)]

    def call(self, net, mode, indices):
        bank = None if mode == "direct" else self.bank
        return infer(
            net, tokenize, self.heads, bank, self.obs, self.p, indices, mode, "cpu"
        )

    def test_mixed_batch_stops_per_row_and_edits_only_real_last_token(self):
        expected = {
            "direct": [0.75, -1.75, 1, -2.5],
            "late": [0.75, -1.75, 0, -2.5],
            "internal": [-0.5, -1.75, -1, -2.5],
            "erased": [1.5, -1.75, 1, -2.5],
        }
        for mode, answers in expected.items():
            for n, keyword in ((8, False), (8, True), (4, True)):
                net = Net(n, keyword)
                score, mid, early, tokens = self.call(net, mode, self.indices)
                for x in (mid, score):
                    self.assertEqual(x.dtype, np.float64)
                for x in (tokens, early):
                    self.assertEqual(x.dtype, np.int64)
                np.testing.assert_array_equal(tokens, [2, 3, 1, 4])
                np.testing.assert_array_equal(mid, [0.75, -1.75, 0.5, -1.25])
                np.testing.assert_array_equal(
                    early, [int(mode in ("direct", "late")), 1, 0, 0]
                )
                np.testing.assert_array_equal(score, answers)
                before = net.blocks[0].seen.clone()
                if mode == "internal":
                    before[0, 1] -= 1
                    before[2, 0] -= 1
                torch.testing.assert_close(net.blocks[net.last].seen, before)
                self.assertIsNone(net.blocks[net.last + 1].seen)
                self.assertTrue(all(not b._forward_pre_hooks for b in net.blocks))

    def test_full_early_batch_skips_next_blocks_and_removes_hooks(self):
        for mode in ("internal", "erased", "direct", "late"):
            net = Net(8, True)
            score, mid, early, tokens = self.call(net, mode, [(1, 2)] * 8)
            np.testing.assert_array_equal(score, np.full(8, -1.75))
            np.testing.assert_array_equal(mid, score)
            np.testing.assert_array_equal(early, np.ones(8))
            np.testing.assert_array_equal(tokens, np.full(8, 3))
            self.assertIsNone(net.blocks[4].seen)
            self.assertTrue(all(not b._forward_pre_hooks for b in net.blocks))

    def test_single_late_correction_adds_in_double_precision(self):
        self.bank.shift[2] = 2**-26
        score = self.call(Net(8, False), "late", [(2, 3)])[0]
        np.testing.assert_array_equal(score, [1.0 + 2**-26])

    def test_reordered_rows_match_singletons_with_both_language_directions(self):
        self.p[1] = 0.65
        batch = [(1, 2), (2, 3), (0, 1), (1, 2)]
        for mode in ("direct", "late", "internal", "erased"):
            result = self.call(Net(8, True), mode, batch)
            solo = [self.call(Net(8, False), mode, [pair]) for pair in batch]
            for column, values in enumerate(result):
                np.testing.assert_array_equal(
                    values, np.concatenate([row[column] for row in solo])
                )
            if mode == "internal":
                np.testing.assert_array_equal(result[0], [-5.5, -1, -0.5, -5.5])

    def test_invalid_batches(self):
        for batch in ([], [(1, 2)] * 9, [(64, 0)], [(0, 4)], [(-1, 0)]):
            with self.assertRaises(ValueError):
                self.call(Net(8, False), "internal", batch)
        with self.assertRaises(ValueError):
            self.call(Net(8, False), "unknown", self.indices)
