import unittest

import numpy as np
import torch
from rtm_repair_memopairwrite_run import Memory, collect, flip
from test_repair_memotopic_features import Char, Net


class TestWrite(unittest.TestCase):
    def test_relation(self):
        z = torch.ones((2, 20))
        z[:, 5] = -1
        z[1, 14:] = -2
        paired = Memory(12)
        single = Memory(12, False)
        self.assertTrue(torch.equal(single(z)[0], single(z)[1]))
        a = paired(z)
        self.assertFalse(torch.equal(a[0], a[1]))
        self.assertTrue(torch.equal(a[:, :3], paired(z, drop="joint")[:, :3]))
        self.assertTrue(
            torch.equal(a, paired(z, drop="joint") + paired(z, drop="individual"))
        )
        z[:, 5] = 1
        self.assertTrue(torch.equal(paired(z)[0], paired(z)[1]))

    def test_corruption(self):
        e = {
            "tokens": torch.ones((4, 3, 5), dtype=torch.long),
            "pastPos": torch.arange(4),
            "features": torch.ones((4, 20)),
            "bits": torch.arange(2),
        }
        flip(e)
        self.assertEqual((e["tokens"] == 0).sum().item(), 12)
        self.assertTrue((e["features"][:, 0] == -1).all())
        flip(e)
        self.assertTrue((e["tokens"] == 1).all())

    def test_tiny(self):
        torch.set_num_threads(1)
        net = Net().eval().requires_grad_(False)
        keys = np.random.default_rng(2).integers(2, size=(16, 8)).repeat(2, 0)
        v = {
            "keys": keys,
            "query": np.array(["train", "reserve"] * 16),
            "cards": np.array([["bike", "train"]] * 32),
            "transport": np.array(["openapi"] * 32),
            "site": np.repeat(["north", "south"], 16),
            "train": np.tile([6, 7], 8),
            "preferred": np.array(["amber"] * 32),
            "steps": np.tile(np.arange(16), (2, 1)),
            "general": ["test"],
        }
        z = collect(net, Char(), v, "cpu", Memory, None, seed=42)
        self.assertEqual(z["amountLogits"].shape, (16, 8, 8))
        self.assertEqual(float(z["restoreError"]), 0)
        self.assertEqual(float(z["generalError"]), 0)
        self.assertFalse(np.allclose(z["slot_router"], 1 / 6))
        self.assertFalse(net.lm_head._forward_pre_hooks)
