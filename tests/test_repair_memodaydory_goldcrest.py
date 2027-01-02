import unittest
from typing import ClassVar

import rtm_repair_memodaydory_goldcrest as g
import torch


class HandChecks(unittest.TestCase):
    def test_kernel(self):
        x = torch.tensor(
            [[[1.0, 0.0], [0.0, 2.0]], [[1.0, 0.0], [0.0, -1.0]]], dtype=g.D
        )
        f = g.joint(x)
        self.assertAlmostEqual(float(f[0] @ f[0]), 1)
        self.assertAlmostEqual(float(f[0] @ f[1]), -1 / 3)

    def test_scalar(self):
        class Net:
            w: ClassVar = {
                "model.layers.1.mixer.down_proj.weight": torch.tensor(
                    [[1.0, -1.0], [1.0, 2.0]], dtype=g.D
                ),
                "model.layers.1.mixer.down_proj.bias": torch.tensor(
                    [1.0, -2.0], dtype=g.D
                ),
            }

            def linear(self, key, x):
                return x @ self.w[key + ".weight"].T + self.w[key + ".bias"]

        h = torch.tensor([[1.0, 2.0]], dtype=g.D)
        s = torch.tensor([-0.5], dtype=g.D)
        write = torch.tensor([1.0, 4.0], dtype=g.D)
        read = torch.tensor([-1.0, 2.0], dtype=g.D)
        args = (Net(), h, h, s, write)
        self.assertTrue(torch.equal(g.forward(*args) @ read, g.contract(*args, read)))

    def test_edits(self):
        x = torch.tensor([1.0, -1.0, 0.0])
        y = torch.tensor([[1.0, -1.0], [1.0, -1.0], [1.0, 1.0]])
        self.assertEqual(g.compose(x, y).tolist(), [-1.0, 1.0, 1.0])
        rows = g.measure(
            y > 0, torch.tensor([[True, False], [True, True], [True, False]]), y > 0
        )
        self.assertEqual(
            (rows["corrected"], rows["lost"], rows["hits"], rows["pairs"]), (1, 1, 4, 1)
        )
