import unittest

import numpy as np
import torch
from rtm_repair_memodayweakwrite_policy import assemble
from rtm_repair_memodayweakwrite_qwen import modify, replay
from rtm_repair_memodayweakwrite_score import effects
from rtm_repair_memodaywriter_core import init


class Ablation(unittest.TestCase):
    def test_controls(self):
        original = np.zeros((10, 9, 16, 16))
        original[3] = 5.0
        out = assemble(original, np.ones((8, 9, 16, 16)))
        self.assertTrue((out[4] == 5).all())
        self.assertTrue((out[5] == 1).all())
        with self.assertRaises(ValueError):
            modify((0, 0, 0, 0), 4)

    def test_endpoints(self):
        block = torch.nn.Module()
        block.post_attention_layernorm = torch.nn.Identity()
        block.mlp = torch.nn.Tanh()
        x = torch.randn(2, 1, 16, 8)
        z = x + x.tanh()
        h = {
            k + "_" + name: torch.zeros(16)
            if name == "bias"
            else torch.full((16, 8), val)
            for name, val in zip(
                ("bias", "w", "sd", "loc"), (0.0, 0.2, 1.0, 0.0), strict=True
            )
            for k in ("avgX", "avgZ")
        }
        a, b, v, u = init(8, "cpu")
        y, _ = replay(block, False, x, z, h, [(a, b, v + 0.2, u + 0.1)] * 3)
        for j in (0, 4, 6):
            torch.testing.assert_close(y[j, [0, 4, 8]], y[j + 1, [0, 4, 8]])
            self.assertFalse(torch.equal(y[j, 3], y[j + 1, 3]))

    def test_differences(self):
        ctx = np.zeros((2, 3, 2, 10, 512, 16))
        ctx[0, 0, 0, 0] = 1
        ctx[1, 0, 0, 4] = 2
        ctx[:, 0, 0, 6] = 3
        ctx[1, 0, 1, 7] = 1
        result = effects({"context": ctx, "restored": True})
        np.testing.assert_array_equal(result["diff"], [[16, 0, 48], [0, 32, 48]])
        np.testing.assert_array_equal(
            result["useful"], [[True, False, True], [False, True, False]]
        )
