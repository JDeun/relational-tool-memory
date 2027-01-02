import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaylifetime_run as live
import torch
from test_repair_memodayplatform_text import Tokenizer


class Series(unittest.TestCase):
    def test_writes_only_at_prefix_boundary(self):
        tok = Tokenizer()
        layer = torch.nn.Identity()
        model = SimpleNamespace(language_model=SimpleNamespace(layers=[None, layer]))
        tail = SimpleNamespace(net=SimpleNamespace(model=model))
        lines = [[1, 2, 3], [2, 1, 3]]

        def fake(tail, ids, device):
            h = torch.tensor(ids)
            y = layer(h)
            changed = (h != y).nonzero()
            self.assertEqual(
                changed.tolist(), [[0, len(ids[0]) - 4], [1, len(ids[0]) - 4]]
            )
            self.assertEqual(tok.decode(y[:, -4].tolist()), "BB")
            self.assertTrue(torch.equal(y[:, -3:], torch.tensor(lines)))
            return 42, h.numel()

        with patch.object(live, "read", fake):
            self.assertEqual(live.fused(tail, tok, 2, 1, lines, "cpu")[0], 42)
        self.assertFalse(layer._forward_pre_hooks)
        with (
            patch.object(live, "read", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            live.fused(tail, tok, 2, 1, lines, "cpu")
        self.assertFalse(layer._forward_pre_hooks)

    def test_prefix_lifetime(self):
        tok = Tokenizer()
        obs = {
            "questions": ["Q?"],
            "reports": np.array([[["a", "b"]] * 4]),
            "display": np.zeros((1, 4), int),
        }
        cache = SimpleNamespace(layers=[], get_seq_length=lambda: 7)
        small = np.zeros((1, 2, 2))
        with (
            patch.object(live.torch, "cuda") as gpu,
            patch.object(live, "prepare", return_value=(cache, 7)) as setup,
            patch.object(live, "read", return_value=(small, 11)),
            patch.object(live, "fused", return_value=(small, 25)),
        ):
            gpu.memory_allocated.return_value = 1
            gpu.max_memory_allocated.return_value = 2
            gpu.max_memory_reserved.return_value = 2
            for k, num in enumerate((0, 4, 1, 1, 1, 0)):
                setup.reset_mock()
                result = live.series(None, tok, 0, k, obs, 1, [3, 1, 0, 2], "cpu")
                self.assertEqual(setup.call_count, num)
                self.assertEqual(result["forwards"].sum(), 4 + num)
                self.assertEqual(result["scores"].shape, (4, 2, 2))
                self.assertEqual(
                    result["tokens"].sum(), 100 if k == 5 else 44 + 7 * num
                )
