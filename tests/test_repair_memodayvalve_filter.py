import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayvalve_filter as mask
import rtm_repair_memodayvalve_run as live
import torch
from rtm_repair_memodaynotice_text import suffix
from test_repair_memodayplatform_text import Tokenizer


class Cache:
    def __init__(self, x):
        self.layers = [
            SimpleNamespace(values=x + 3),
            SimpleNamespace(),
            SimpleNamespace(values=x),
        ]

    def get_seq_length(self):
        return self.layers[-1].values.shape[-2]


class Net(torch.nn.Module):
    def forward(self, input_ids, past_key_values, use_cache, logits_to_keep):
        self.actual = input_ids
        past_key_values.layers[-1].values = torch.cat(
            [
                past_key_values.layers[-1].values,
                torch.zeros(len(input_ids), 1, input_ids.shape[1], 2),
            ],
            dim=2,
        )
        return SimpleNamespace(
            logits=torch.zeros(len(input_ids), 1, 8), past_key_values=past_key_values
        )


class CacheFilter(unittest.TestCase):
    def test_cache_selects_without_choice(self):
        tok = Tokenizer()
        v = torch.tensor(
            [
                [[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]],
                [[[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]]],
            ]
        )
        cache = Cache(v)
        self.assertEqual(mask.slots(cache, (0, 1))[0], 2)
        tail = SimpleNamespace(net=Net(), ids=torch.arange(8))
        for flag in (0, 1):
            layout = mask.fields(tok, 0, "question?", ["alpha", "beta"], flag)
            self.assertEqual(
                layout[0], suffix(tok, 0, "question?", ["alpha", "beta"], flag)
            )
            for inv in (False, True):
                _, _, s = mask.filtered_read(tail, cache, layout, (0, 1), 2, "cpu", inv)
                np.testing.assert_array_equal(s[:, 0, :].numpy(), np.eye(2))
                for i, row in enumerate(tail.net.actual.tolist()):
                    z = tok.decode(row)
                    keep = (i // 2) ^ inv
                    self.assertIn(("alpha", "beta")[keep], z)
                    self.assertNotIn(("beta", "alpha")[keep], z)
                    self.assertIn("question?", z)
                    for a, b, owner in zip(
                        row, layout[0][i % 2], layout[1], strict=True
                    ):
                        self.assertEqual(a, layout[2] if owner == 1 - keep else b)
                self.assertFalse(tail.net._forward_pre_hooks)
        self.assertEqual(cache.get_seq_length(), 3)

    def test_tie_keeps_a(self):
        y, s = mask.SourceFilter()(
            torch.tensor([[1, 2, 3]]),
            torch.zeros(1, 3, 2),
            torch.tensor([0, 1, -1]),
            99,
        )
        self.assertEqual(y.tolist(), [[1, 99, 3]])
        self.assertFalse(s.any())

    def test_readout_shapes(self):
        tok = Tokenizer()
        tail = SimpleNamespace(net=Net(), ids=torch.arange(8))

        def prefill(net, ids, writes, dest):
            return Cache(torch.ones(len(ids), 1, ids.shape[1], 2))

        obs = {
            "reports": np.array([[["aa", "bb"]] * 4]),
            "display": np.array([[1, 0, 0, 1]]),
            "questions": ["Q?"],
        }
        with (
            patch.object(live, "prefill", prefill),
            patch.object(
                live,
                "read",
                side_effect=lambda tail, lines, device, cache=None, rows=1, digits=2: (
                    np.zeros((rows, len(lines), digits)),
                    4,
                ),
            ),
        ):
            o = live.diagnostic(tail, tok, 0, 0, obs, "cpu")
            self.assertEqual(o["scores"].shape, (3, 7, 4, 2, 2))
            self.assertEqual(o["slots"].shape, (7, 3, 2))
            self.assertEqual(o["directScores"].shape, (2, 4, 2, 2))
            with patch.object(live.torch, "cuda") as gpu:
                gpu.memory_allocated.return_value = 1
                gpu.max_memory_allocated.return_value = 2
                gpu.max_memory_reserved.return_value = 3
                for k in range(5):
                    row = live.series(tail, tok, 0, k, obs, 1, 0.0, "cpu")
                    self.assertEqual(row["timedCosine"].shape, (4, 2))
                    self.assertEqual(row["forwards"].sum(), 4 + int(k > 0))
