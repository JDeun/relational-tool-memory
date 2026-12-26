"""Check causal donor placement and isolation without loading a checkpoint."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from rtm_repair_memodaybranch_live import ask, direct, prefill


class Toy:
    def __init__(self):
        self.block = torch.nn.Identity()
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(layers=[None, self.block])
        )
        self.calls = 0

    def __call__(self, input_ids, use_cache, logits_to_keep, past_key_values=None):
        self.calls += 1
        state = self.block(input_ids.float().unsqueeze(2))
        if past_key_values is None:
            store = State(state)
        else:
            store = past_key_values
            store.value = torch.cat((store.value, state), 1)
        score = store.value[:, 2:3, :].expand(-1, -1, 8)
        return SimpleNamespace(logits=score, past_key_values=store)


class State:
    def __init__(self, value):
        self.value = value

    def get_seq_length(self):
        return self.value.shape[1]


class CheckBranch(unittest.TestCase):
    def test_donor_and_restored(self):
        net = Toy()
        tokens = torch.tensor([[4, 7, 0]] * 3)
        cache = prefill(net, tokens, [(1, 0), (2, 1)], 2)
        self.assertEqual(net.calls, 1)
        self.assertFalse(net.block._forward_pre_hooks)
        self.assertEqual(tokens[:, 2].tolist(), [0, 0, 0])
        tail = SimpleNamespace(net=net, ids=torch.arange(8))
        for digit in [1, 3, 6]:
            small, delta, cost = ask(tail, cache, torch.full((3, 1), digit), "cpu")
            np.testing.assert_array_equal(small[:, 0], [0, 4, 7])
            self.assertEqual(delta, 3.0)
            self.assertEqual(cache.get_seq_length(), 3)
            self.assertTrue(min(cost) >= 0)
        self.assertEqual(net.calls, 4)

    def test_hook_removal_after_failure(self):
        net = Toy()
        with self.assertRaises(ValueError):
            prefill(net, torch.tensor([[4, 7, 0]]), [(0, 2)], 2)
        self.assertFalse(net.block._forward_pre_hooks)

    def test_two_row_profile(self):
        net = Toy()
        cache = prefill(net, torch.tensor([[4, 7, 0]] * 2), [(0, 0), (1, 1)], 2)
        tail = SimpleNamespace(net=net, ids=torch.arange(8))
        scores, delta, _ = ask(tail, cache, torch.ones(2, 1, dtype=torch.long), "cpu")
        self.assertEqual(delta, 3)
        self.assertEqual(scores[:, 0].tolist(), [4, 7])
        self.assertEqual(cache.get_seq_length(), 3)

    def test_index(self):
        pairs = np.arange(16).reshape(2, 4, 2)
        out, _ = direct(pairs, np.array([1, 0]))
        np.testing.assert_array_equal(out, [[1, 3, 5, 7], [8, 10, 12, 14]])
