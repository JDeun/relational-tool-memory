import unittest

import numpy as np
import rtm_repair_memodaydory_redwingfinch as t
import torch


class Compare(unittest.TestCase):
    def test_decision(self):
        q = np.array([[[0.0, 1.0], [0.75, 0.25]]])
        y = np.array([[[1.0, 0, 0, 0], [0, 0, 0, 1.0]]])
        out = t.explicit({"q": q, "info": {"prob": y, "ignore": y}})
        self.assertTrue(torch.equal(out["direct"], -out["opposite"]))
        self.assertEqual(float(out["pool"].abs().sum()), 0.0)

    def test_residual(self):
        class Net:
            def layer(self, x, j):
                return x * 2

        x = torch.zeros(2, 9, 8)
        for j in range(3):
            self.assertEqual(
                float(t.forward(Net(), x, j, x[:, 0] + 1).min()), 2 ** (3 - j)
            )
