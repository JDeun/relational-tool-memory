import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaytwoslot_run as live
import torch
from rtm_repair_memodaytwoslot_data import ARMS, assignments
from test_repair_memodayplatform_text import Tokenizer
from test_repair_memodayvalve_filter import Cache


class Fake(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Identity()
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(layers=[None, self.layer])
        )

    def forward(
        self, input_ids, past_key_values=None, use_cache=True, logits_to_keep=1
    ):
        if past_key_values is None:
            h = torch.nn.functional.one_hot(input_ids, num_classes=128).float()
            v = self.layer(h)
            cache = Cache(v[:, None])
        else:
            cache = past_key_values
            old = cache.layers[2].values
            cache.layers[2].values = torch.cat(
                [old, torch.zeros((len(old), 1, input_ids.shape[1], old.shape[-1]))],
                dim=2,
            )
        return SimpleNamespace(
            logits=torch.zeros(len(input_ids), 1, 8), past_key_values=cache
        )


class Addresses(unittest.TestCase):
    def test_layout(self):
        tok = Tokenizer()
        obs = assignments(12)
        self.assertEqual(len(ARMS), 20)
        self.assertEqual(len(set(map(tuple, obs["symbols"]))), 32)
        for i in range(32):
            lines, donors, pos, writes = live.plan(tok, i, obs, 1)
            self.assertEqual(len(set(donors + pos)), 4)
            self.assertLess(max(donors), min(pos))
            self.assertEqual(pos.index(max(pos)), 1 - obs["taskOrder"][i])
            self.assertEqual(sum(t == 0 for t, _, _ in writes), 2)
            self.assertEqual(len(lines), 20)
            self.assertEqual(lines[12], lines[0])
            self.assertEqual(lines[8], lines[16])

    def test_end_to_end_orthogonal_slots(self):
        tok = Tokenizer()
        obs = assignments(5)
        obs.update(
            reports=np.tile(["red", "blue"], (64, 4, 1)),
            display=np.zeros((64, 4), int),
            questions=["Q?"] * 64,
        )
        tail = SimpleNamespace(net=Fake(), ids=torch.arange(8))
        for i in (1, 2):
            row = live.trial(tail, tok, i, obs, 1, "cpu")
            codes = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
            self.assertEqual(row["scores"].shape, (2, 20, 4, 2, 2))
            self.assertEqual(row["slots"].shape, (20, 4, 128))
            np.testing.assert_array_equal(
                row["actualRoute"][:12], np.tile(codes, (3, 1))
            )
            np.testing.assert_array_equal(row["actualRoute"][12:16], codes[:, ::-1])
            np.testing.assert_array_equal(row["actualRoute"][17:], codes[[1, 3, 1]])
            np.testing.assert_array_equal(row["slots"][:4], row["slots"][12:16])
            np.testing.assert_array_equal(row["slots"][8], row["slots"][16])
            self.assertFalse(tail.net._forward_pre_hooks)
            self.assertFalse(tail.net.layer._forward_pre_hooks)
