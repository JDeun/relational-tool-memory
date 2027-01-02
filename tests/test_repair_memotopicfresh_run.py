import unittest

import numpy as np
import torch
from rtm_repair_memotopicfresh_run import Memory, collect, similarities
from test_repair_memotopic_features import Char, Net


class TestFreshRun(unittest.TestCase):
    def test_replay(self):
        torch.set_num_threads(1)
        net = Net().eval().requires_grad_(False)
        n = 272
        v = {
            "keys": np.random.default_rng(5).integers(2, size=(n, 8)),
            "query": np.repeat("buy", n),
            "cards": np.tile(["bike", "car"], (n, 1)),
            "preferred": np.repeat("amber", n),
            "transport": np.repeat("openapi", n),
            "site": np.repeat(["north", "south"], [256, 16]),
        }
        raw = {
            "keys": v["keys"],
            "scale": np.ones(6, np.float32),
            "sim": similarities(net, Char(), v, "cpu"),
            "layer": len(net.model.language_model.layers) // 3,
        }
        for prefix in ("slot", "external"):
            m = Memory(net.lm_head.weight.shape[1])
            raw.update({prefix + "_" + k: t.numpy() for k, t in m.state_dict().items()})
        z = collect(net, Char(), v, raw, "cpu")
        self.assertEqual(z["logits"].shape, (16, 6, 8))
        np.testing.assert_array_equal(z["weights"][0], raw["slot_router"])
        self.assertFalse(net.lm_head._forward_pre_hooks)
        del raw["slot_router"]
        with self.assertRaises(RuntimeError):
            collect(net, Char(), v, raw, "cpu")
