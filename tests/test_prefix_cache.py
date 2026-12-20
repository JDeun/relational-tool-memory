"""CPU-only prefix checks with toy token IDs, cache layers and hook targets."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_prefix_cache as p
import torch


class Cache:
    def __init__(self, n=3, recurrent=0):
        self.length = n
        self.layers = [
            SimpleNamespace(
                conv_states={0: torch.full((1, 2, 3), float(i))},
                recurrent_states={0: torch.full((1, 2, 2, 2), float(-i))},
            )
            for i in range(recurrent)
        ]
        keys = torch.arange(2 * n, dtype=torch.float32).reshape(1, 1, n, 2)
        self.layers.append(SimpleNamespace(keys=keys, values=keys.double() + 1))

    def get_seq_length(self):
        return self.length


class PrefixState(unittest.TestCase):
    def test_split_uses_the_exact_token_boundary_without_an_extra_bos(self):
        table = {
            "record": [1, 9, 12],
            "record query": [1, 9, 12, 28, 29],
            "query": [1, 91],
            "recordquery": [1, 9, 14, 31],
        }

        def tokenizer(s, return_tensors):
            self.assertEqual(return_tensors, "pt")
            return SimpleNamespace(input_ids=torch.tensor([table[s]]))

        left, right, full = p.split(tokenizer, "record", " query")
        self.assertEqual(right.tolist(), [[28, 29]])
        self.assertTrue(torch.equal(torch.cat((left, right), dim=1), full))
        for suffix in ("query", ""):
            with self.assertRaises(ValueError):
                p.split(tokenizer, "record", suffix)

    def test_hybrid_dictionary_sizes_and_independent_copies(self):
        cache = Cache(recurrent=18)
        layers = [SimpleNamespace(linear_attn=True) for _ in range(18)] + [object()]
        sizes = p.inspect(cache, 3, "qwen", layers)
        self.assertEqual(sizes.shape, (19, 4))
        np.testing.assert_array_equal(sizes[0], [0, 1, 24, 32])
        np.testing.assert_array_equal(sizes[-1], [18, 0, 24, 48])
        tensors = p.tensors(cache)
        self.assertEqual(len(tensors), 38)
        self.assertIs(tensors[0, "conv_states", 0], cache.layers[0].conv_states[0])
        self.assertIs(
            tensors[17, "recurrent_states", 0], cache.layers[17].recurrent_states[0]
        )
        first, second = p.clone(cache), p.clone(cache)
        for k, value in p.tensors(first).items():
            self.assertNotEqual(value.data_ptr(), tensors[k].data_ptr())
            value.add_(7)
            self.assertFalse(torch.equal(value, tensors[k]))
            self.assertTrue(torch.equal(p.tensors(second)[k], tensors[k]))
        cache.layers[0].recurrent_states[0].fill_(float("nan"))
        with self.assertRaises(ValueError):
            p.inspect(cache, 3, "qwen", layers)

    def test_aliases_missing_or_short_prefixes_are_rejected(self):
        class Alias(Cache):
            def __deepcopy__(self, memo):
                return self

        for invalid in (Alias(), SimpleNamespace(layers=[])):
            with self.assertRaises(ValueError):
                p.clone(invalid)
        layers = [
            object(),
            SimpleNamespace(self_attn=SimpleNamespace(is_kv_shared_layer=True)),
        ]
        cache = Cache()
        np.testing.assert_array_equal(
            p.inspect(cache, 3, "gemma", layers), [[0, 0, 24, 48]]
        )
        with self.assertRaises(ValueError):
            p.inspect(cache, 4, "gemma", layers)
        cache.layers[0].values = cache.layers[0].values[..., :2, :]
        with self.assertRaises(ValueError):
            p.inspect(cache, 3, "gemma", layers)
        extra = Cache()
        extra.layers.extend(Cache().layers)
        with self.assertRaises(ValueError):
            p.inspect(extra, 3, "gemma", layers)
        with self.assertRaises(ValueError):
            p.inspect(Cache(), 3, "gemma", layers[:1])

    def test_restore_requires_append_only_kv_and_all_recurrent_updates(self):
        original = Cache(recurrent=18)
        saved = {k: v.clone() for k, v in p.tensors(original).items()}
        seq = torch.tensor([[21, 22]])

        def advance(_, tokens, labels, branch, save, audit):
            self.assertIsNot(branch, original)
            self.assertTrue(save)
            self.assertFalse(audit)
            count = tokens.size(1)
            branch.length += count
            for row in branch.layers[:-1]:
                row.conv_states[0].add_(1)
                row.recurrent_states[0].add_(1)
            attention = branch.layers[-1]
            for field in ("keys", "values"):
                old = getattr(attention, field)
                setattr(attention, field, torch.cat((old, old[..., :count, :]), dim=-2))
            if fault == "short":
                branch.length -= 1
            elif fault in ("keys", "values"):
                getattr(attention, fault)[0, 0, 0, 0] += 1
            elif fault:
                getattr(branch.layers[0], fault)[0].sub_(1)
            return np.zeros(2), np.zeros(3), branch, [0, 0]

        with patch.object(p, "step", advance):
            fault = None
            _, _, usage, _ = p.restore(None, original, seq, [0, 1], False)
            self.assertEqual(usage, [0, 0, 18, 18])
            for fault in ("keys", "values", "short", "conv_states", "recurrent_states"):
                with self.subTest(fault=fault), self.assertRaises(ValueError):
                    p.restore(None, original, seq, [0, 1], False)
        self.assertEqual(original.get_seq_length(), 3)
        for k, t in p.tensors(original).items():
            self.assertTrue(torch.equal(t, saved[k]))


class ToyLayer(torch.nn.Module):
    def __init__(self, index):
        super().__init__()
        self.self_attn = torch.nn.Module()
        self.self_attn.layer_idx = index
        self.self_attn.layer_type = "full_attention"
        self.self_attn.is_kv_shared_layer = index == 1

    def forward(self, hidden, per_layer, *, position_ids, shared_kv_states):
        self.self_attn(hidden, shared_kv_states=shared_kv_states)
        return hidden


class ToyNetwork:
    def __init__(self):
        self.layers = [ToyLayer(0), ToyLayer(1)]
        for layer in self.layers:
            layer.self_attn.forward = lambda x, **kw: x
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=self.layers))
        self.lm_head = torch.nn.Identity()
        self.fault = None

    def __call__(self, input_ids, past_key_values, use_cache, logits_to_keep):
        n = past_key_values.get_seq_length()
        hidden = input_ids.float().unsqueeze(-1).repeat(1, 1, 3)
        positions = torch.arange(n, n + input_ids.size(1))[None]
        per = hidden if self.fault != "per_layer" else None
        key = torch.zeros((1, 1, n + input_ids.size(1), 2))
        value = key[..., 1:, :] if self.fault == "short" else key
        for layer in self.layers:
            hidden = layer(
                hidden,
                per,
                position_ids=positions + int(self.fault == "position"),
                shared_kv_states={"full_attention": (key, value)},
            )
        logits = self.lm_head(hidden[:, -logits_to_keep:])
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


class SharedHooks(unittest.TestCase):
    def test_shared_length_positions_and_suffix_only_layer_inputs(self):
        fake = ToyNetwork()
        for fault in ("per_layer", "position", "short"):
            fake.fault = fault
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                p.step(fake, torch.tensor([[8, 9]]), [0, 2], Cache(), True, True)
        fake.fault = None
        logits, hidden, _, usage = p.step(
            fake, torch.tensor([[8, 9]]), [0, 2], Cache(), True, True
        )
        np.testing.assert_array_equal(logits, [9, 9])
        np.testing.assert_array_equal(hidden, [9, 9, 9])
        self.assertEqual(usage, [1, 2])
        for module in (fake.lm_head, *fake.layers, *(x.self_attn for x in fake.layers)):
            self.assertFalse(module._forward_pre_hooks)
