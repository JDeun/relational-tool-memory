import unittest

import numpy as np
import rtm_repair_memodaydory_goldenpipit as g
import torch


class Raw(unittest.TestCase):
    def test_token(self):
        x = g.tokens(np.ones((2, 6, 4)), np.ones((2, 3)), (0.5, 0.0), np.zeros((2, 8)))
        self.assertEqual(g.memory(x).shape, (2, 2, 36))
        self.assertTrue(torch.equal(g.flip(g.flip(x)), x))
        y = x.clone()
        y[:, :6, 4] += 10
        self.assertTrue(torch.equal(g.memory(x), g.memory(y)))

    def test_order(self):
        x = torch.ones(1, 9, 8, dtype=g.D)
        x[:, 0, 1] = -1
        self.assertFalse(torch.equal(g.memory(x)[:, 0], g.memory(x)[:, 1]))
