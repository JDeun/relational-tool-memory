import unittest

import numpy as np
import rtm_repair_memodaydory_chestnutpetrel as q
import torch


class Joined(unittest.TestCase):
    def test_read(self):
        rng = np.random.default_rng(80999001)
        dev = q.c.draw(rng, 16, 5)
        net = q.d.model(np.ones(16) / 16, [0.7, 0.5])
        (u, v, mu, y), t = q.data(dev, net, q.e.matrix(net))
        torch.testing.assert_close((u + v * y) / (1 + mu * y), t, atol=1.0e-12, rtol=0)

    def test_size(self):
        vals = q.b.init(np.random.default_rng(80999002))
        self.assertEqual(sum(z.numel() for z in vals), 72)
