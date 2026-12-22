import unittest

import numpy as np
import torch
from rtm_repair_memodriftpair_run import collect, perturb, similarities
from rtm_repair_memotopic_layer import Memory
from test_repair_memotopic_features import Char, Net


class TestChange(unittest.TestCase):
    def test_prompt_fixed(self):
        features = torch.arange(28).reshape(2, 14)
        for name, base in zip(
            ("swapSlot", "swapExternal", "swapNoIndividuals"),
            ("slot", "external", "noIndividuals"),
            strict=True,
        ):
            arm, edited = perturb(features, name)
            self.assertEqual(arm, base)
            self.assertEqual((edited != features).sum(), 4)
            torch.testing.assert_close(edited[:, [5, 7]], -features[:, [5, 7]])
        torch.testing.assert_close(perturb(features, "restore")[1], features)
        torch.testing.assert_close(features, torch.arange(28).reshape(2, 14))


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
        self.assertEqual(z["logits"].shape, (16, 9, 8))
        np.testing.assert_array_equal(z["weights"][0], raw["slot_router"])
        np.testing.assert_array_equal(z["logits"][:, 0], z["logits"][:, -1])
        self.assertFalse(net.lm_head._forward_pre_hooks)
        del raw["slot_router"]
        with self.assertRaises(RuntimeError):
            collect(net, Char(), v, raw, "cpu")
