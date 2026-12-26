import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from rtm_repair_grounded_live import ordinary
from rtm_repair_querybank_layer import QueryMemory


def tokenize(prompt, return_tensors):
    assert return_tensors == "pt"
    return SimpleNamespace(input_ids=torch.ones((1, len(prompt)), dtype=torch.long))


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = (torch.nn.Identity(), torch.nn.Identity())
        self.order = (0, 1)
        self.trace = []

    def forward(self, input_ids, use_cache, logits_to_keep):
        assert not use_cache and logits_to_keep == 1
        h = torch.tensor([1.0, 0.99, -0.5]).expand(*input_ids.shape, 3)
        for i in self.order:
            h = self.blocks[i](h)
        self.trace.append(h)
        return SimpleNamespace(logits=h[:, -1:])


class Ordinary(unittest.TestCase):
    def setUp(self):
        self.net = Tiny()
        self.memory = QueryMemory(
            np.zeros((16, 4, 4, 4)), torch.tensor([0.0, 1.0, 0.0])
        )
        self.prompts = ["q" * n for n in range(1, 25)]

    def check(self, mid, late):
        return ordinary(
            self.net,
            tokenize,
            "cpu",
            self.prompts,
            self.net.blocks,
            self.memory,
            mid,
            late,
        )

    def tearDown(self):
        self.assertFalse(any(b._forward_pre_hooks for b in self.net.blocks))

    def test_ordinary_and_forced(self):
        mid = np.linspace(-1, 1, 24)
        late = mid[::-1]
        with patch.object(self.memory, "write", wraps=self.memory.write) as spy:
            result = self.check(mid, late)
        self.assertEqual(spy.call_count, 48)
        self.assertEqual(len(self.net.trace), 72)
        self.assertEqual(len(result), 7)
        for values in result.values():
            self.assertEqual(values.shape, (24,))
            self.assertTrue(np.isfinite(values).all())
        self.assertEqual(result["staleKL"].dtype, np.float64)
        np.testing.assert_array_equal(result["liveTokens"], np.arange(1, 25))
        np.testing.assert_array_equal(result["liveFirst"], 0)
        np.testing.assert_array_equal(result["liveLast"], 0)
        np.testing.assert_array_equal(result["liveError"], 0)
        self.assertTrue(result["staleTop"].any())
        for i in range(24):
            a, b, c = self.net.trace[3 * i : 3 * i + 3]
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(a[:, :-1], c[:, :-1]))
            base = a[0, -1].numpy()
            after = base.copy()
            for scale, value in ((0.04, mid[i]), (0.02, late[i])):
                after[1] += scale * value * np.linalg.norm(after.astype(float))
            np.testing.assert_array_equal(c[0, -1].numpy(), after)
            self.assertEqual(result["staleTop"][i], after.argmax())
            self.assertEqual(result["staleError"][i], abs(after - base).max())
            p, q = np.exp(base.astype(float)), np.exp(after.astype(float))
            p, q = p / p.sum(), q / q.sum()
            expected = np.sum(p * np.log(p / q))
            self.assertAlmostEqual(result["staleKL"][i], expected, places=14)

    def test_missing_repeated_and_reversed_stages(self):
        for order in ((0,), (1, 0), (0, 0, 1), (0, 1, 1)):
            self.net.order = order
            with self.assertRaises(ValueError):
                self.check(np.zeros(24), np.ones(24))
            self.assertFalse(any(b._forward_pre_hooks for b in self.net.blocks))

    def test_exception_cleanup(self):
        with (
            patch.object(self.memory, "write", side_effect=RuntimeError("failed")),
            self.assertRaisesRegex(RuntimeError, "failed"),
        ):
            self.check(np.ones(24), np.zeros(24))
        self.assertEqual(len(self.net.trace), 2)

    def test_invalid_and_zero_signals(self):
        for invalid in (np.zeros((24, 1)), np.full(24, np.nan), np.full(24, -1.1)):
            with self.assertRaises(ValueError):
                self.check(np.zeros(24), invalid)
        self.assertFalse(self.net.trace)
        result = self.check(np.zeros(24), np.zeros(24))
        self.assertFalse(result["staleError"].any())
        self.assertFalse(result["staleKL"].any())
