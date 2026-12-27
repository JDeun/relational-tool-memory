import unittest

import rtm_repair_memodaydory_parrotfinch as r
import torch


class Types(unittest.TestCase):
    def test_order(self):
        self.assertTrue(torch.equal(r.index(r.OBS), torch.arange(8)))
        self.assertTrue(torch.equal(r.groups(r.OBS), r.groups(-r.OBS)))

    def test_negate(self):
        u = r.empirical(r.OBS[:, 0], r.OBS)
        self.assertTrue(torch.equal(u, -u.flip(0)))
        self.assertTrue(torch.allclose(u, r.OBS[:, 0] / 2))
