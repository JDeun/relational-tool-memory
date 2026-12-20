"""Small causal tensor fixtures. No checkpoint, tokenizer files or experiment data."""

import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

import numpy as np
import rtm_prefix_table as tables
import torch


class Tokenizer:
    pad_token_id = 255

    def __call__(self, text, return_tensors):
        return SimpleNamespace(input_ids=torch.tensor([[1, *text.encode()]]))


class State:
    def __init__(self, ids):
        keys = ids[:, None, :, None]
        self.layers = [SimpleNamespace(keys=keys, values=keys.clone())]

    def get_seq_length(self):
        return self.layers[0].keys.size(-2)

    def reorder_cache(self, indices):
        layer = self.layers[0]
        layer.keys = layer.keys.index_select(0, indices)
        layer.values = layer.values.index_select(0, indices)


class Toy:
    def __init__(self, fault=None):
        self.lm_head = torch.nn.Identity()
        shared = SimpleNamespace(self_attn=SimpleNamespace(is_kv_shared_layer=True))
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(layers=[object(), shared])
        )
        self.fault = fault
        self.batches = []

    def __call__(self, input_ids, past_key_values, use_cache, logits_to_keep):
        n = input_ids.size(1)
        ids = input_ids
        if past_key_values is not None:
            ids = torch.cat((past_key_values.layers[0].keys[:, 0, :, 0], ids), dim=1)
        # A nonzero pad changes the answer if the wrong position is read.
        totals = ids.cumsum(dim=1)[:, -n:].float()
        if isinstance(logits_to_keep, int):
            totals = totals[:, -logits_to_keep:]
        else:
            self.batches.append((n, logits_to_keep.tolist()))
            totals = totals[:, logits_to_keep]
            if self.fault == "logits":
                totals += 1
            if self.fault == "prefix":
                ids[1, 0] += 1
        h = torch.stack((totals, -totals, totals * 2), dim=-1)
        return SimpleNamespace(
            logits=self.lm_head(h), past_key_values=State(ids) if use_cache else None
        )


def _text():
    prompts = []
    displays = []
    for i in range(28):
        a, b = f"{i}\nProblem: old\nA = α", f"β\nB = {i}"
        for question in ("one", "two", "a\nb\nc", "more\nProblem: λ"):
            s = f"Problem: {i} {question}\nAnswer:"
            prompts.append(s)
            for left, right in ((a, b), (b, a)):
                displays.append(f"Stored codes:\nA = {left}\nB = {right}\n{s}")
    return {
        "table": np.random.default_rng(81).permutation(displays),
        "prompts": np.array(prompts),
    }


class PrefixTable(unittest.TestCase):
    def test_exact_lengths_original_order_and_valid_last_positions(self):
        text, net, tok = _text(), Toy(), Tokenizer()
        with redirect_stdout(io.StringIO()) as log:
            values, lengths, meta = tables.table(net, tok, "gemma", text, [2, 1])
        seq = [[1, *s.encode()] for s in text["table"]]
        np.testing.assert_array_equal(lengths, [len(x) for x in seq])
        sums = np.array([sum(x) for x in seq])
        np.testing.assert_array_equal(values, np.column_stack((2 * sums, -sums)))
        self.assertEqual(len(net.batches), 56)
        for n, requested in net.batches:
            self.assertEqual(len(requested), 3)
            self.assertEqual(requested[-1], n - 1)
        self.assertEqual(
            log.getvalue().splitlines(), [f"tables {n}" for n in range(4, 57, 4)]
        )
        self.assertEqual(meta["maxError"], 0)
        self.assertEqual(meta["reusedTokens"], 3 * meta["prefixTokens"])
        self.assertEqual(
            meta["cachedTokens"],
            int(lengths.sum()) - meta["reusedTokens"] + meta["paddingTokens"],
        )
        self.assertGreater(meta["paddingTokens"], 0)
        self.assertEqual(meta["maxBatchCacheBytes"], 2 * meta["maxCacheTensorBytes"])
        json.dumps(meta, allow_nan=False)

    def test_refuses_corrupt_expansion_incompatible_logits_and_missing_tables(self):
        text = _text()
        for fault, error in (("prefix", ValueError), ("logits", ArithmeticError)):
            with self.assertRaises(error):
                tables.table(Toy(fault), Tokenizer(), "gemma", text, [0, 1])
        text["table"][0] = text["table"][1]
        with self.assertRaises(ValueError):
            tables.table(Toy(), Tokenizer(), "gemma", text, [0, 1])
