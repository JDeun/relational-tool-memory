import unittest

import rtm_repair_memodaydory_rockwren as rw
import torch


class Cache(unittest.TestCase):
    def test_additive(self):
        g = rw.g
        net = g.Dory(*g.fixture(10101391, rows=1, length=2)[:2], g.recurrent)
        x = torch.arange(32, dtype=g.D).view(2, 2, 8) / 9 - 1
        _, past = g.step(net, x[:, 0], g.mat_step, 4)
        second = g.step(net, x[:, 1], g.mat_step, 4, past)[0]
        for expanded in [True, False]:
            y = x[:, 1] + sum(rw.partial(net, x, i, expanded) for i in (0, 1))
            torch.testing.assert_close(y, second, atol=1e-12, rtol=0)

    def test_coordinate(self):
        u = torch.tensor([1.0, 0.0])
        h = rw.encode(torch.ones(2, 2, 2), u, torch.zeros(2, 2))
        self.assertTrue((h[:, :, 0] == 0).all() and (h[:, :, 1] == 1).all())
