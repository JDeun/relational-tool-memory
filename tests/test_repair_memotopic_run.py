import unittest

import numpy as np
import torch
from rtm_repair_memotopic_run import Memory, collect, evidence
from test_repair_memotopic_features import Char, Net


class Train(unittest.TestCase):
    def test_scale(self):
        sim = np.ones((32, 2, 6), np.float32)
        sim[:16, 1] = 0.98
        key = np.zeros((32, 8))
        x, s = evidence(key, sim, 16)
        sim[16:, 0] = -1
        y, t = evidence(key, sim, 16)
        np.testing.assert_array_equal(x[:16], y[:16])
        np.testing.assert_array_equal(s, t)

    def test_tiny(self):
        torch.set_num_threads(1)
        net = Net().eval().requires_grad_(False)
        keys = np.random.default_rng(2).integers(2, size=(32, 8))
        v = {
            "keys": keys,
            "query": np.array(["train", "reserve"] * 16),
            "cards": np.array([["bike", "train"]] * 32),
            "transport": np.array(["openapi", "mcp"] * 16),
            "site": np.repeat(["north", "south"], 16),
            "train": np.tile([0, 7], (16, 1)),
            "preferred": np.array(["amber"] * 32),
            "steps": np.tile(np.arange(16), (2, 1)),
            "task": np.arange(2),
            "general": ["test"],
        }
        z = collect(net, Char(), v, "cpu", Memory, None, seed=42)
        self.assertEqual(z["pred"].shape, (16, 8, 2))
        self.assertEqual(float(z["restoreError"]), 0)
        self.assertEqual(float(z["generalError"]), 0)
        self.assertFalse(np.allclose(z["slot_router"], 1 / 6))
        np.testing.assert_array_equal(
            z["tokens"][np.arange(32), 0, z["pastPos"]], z["bits"][v["keys"][:, 0]]
        )
        self.assertFalse(net.lm_head._forward_pre_hooks)
