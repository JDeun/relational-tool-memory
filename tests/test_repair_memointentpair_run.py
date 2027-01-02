import unittest

import numpy as np
import torch
from rtm_repair_memointentpair_run import Memory, Selected, collect, route, similarities
from test_repair_memotopic_features import Char, Net


class Intervention(unittest.TestCase):
    def test_selected(self):
        x = torch.ones(2, 20)
        x[:, 5] = -1
        x[:, 8] = torch.arange(2)
        m = Selected(12)
        torch.testing.assert_close(m.relation(x), torch.tensor([-1.0, 1.0]))
        x[:, 5].neg_()
        torch.testing.assert_close(m.relation(x), torch.ones(2))

    def test_order(self):
        sim = np.zeros((4, 2, 6))
        choices = np.array([[4, 1], [1, 1], [7, 1], [5, 1]])
        c, u, _ = route(choices, sim, np.ones(6), np.ones(6))
        np.testing.assert_array_equal(c, [0, 1, 1, 0])
        np.testing.assert_array_equal(u, [0.5, -0.5, -0.5, 0.5])
        tie = route(choices * 0, sim, np.ones(6), np.ones(6))[0]
        np.testing.assert_array_equal(tie, [0, 1, 0, 1])
        sim[:, 0, 0] = [1, 0, 0, 1]
        np.testing.assert_array_equal(
            route(choices * 0, sim, np.ones(6), np.ones(6))[0], c
        )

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
            "general": ["test"],
        }
        mem = Memory(net.lm_head.weight.shape[1])
        raw = {
            a + "_" + k: t.detach().numpy().copy()
            for a in ("slot", "single", "external")
            for k, t in mem.state_dict().items()
        }
        raw.update(
            scale=np.ones(6, np.float32),
            keys=keys,
            sim=similarities(net, Char(), v, "cpu"),
            layer=len(net.model.language_model.layers) // 3,
        )
        x = collect(net, Char(), v, raw, "cpu")
        self.assertEqual(x["amountLogits"].shape, (16, 9, 8))
        np.testing.assert_array_equal(x["restoreError"], 0)
        np.testing.assert_array_equal(x["generalMax"], 0)
