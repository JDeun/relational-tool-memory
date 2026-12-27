import unittest

import rtm_repair_memodaydory_carduelis as t
import torch


class Repair(unittest.TestCase):
    def setUp(self):
        u, v, z = torch.eye(3, dtype=torch.float64)
        self.net = t.w.Model(
            torch.stack((u, v, z)), torch.eye(3, dtype=torch.float64), t.w.BASE
        )
        ones = torch.ones(2, dtype=torch.float64)
        x = torch.stack((torch.stack((u, v)), torch.stack((u, -v))))
        self.d = t.m.Input(
            x, ones, ones[:, None].expand(-1, 3), ones[:, None].expand(-1, 2)
        )
        self.b = t.w.Sample(self.d, ones, x, ones, ones.bool())

    def test_suppress(self):
        model, used = t.update(self.net, self.b, 1)
        self.assertFalse(used)
        self.assertTrue(torch.equal(model.vec, self.net.vec))

    def test_conditional(self):
        signs = torch.tensor([1.0, -1.0], dtype=torch.float64)
        model, used = t.update(self.net, self.b._replace(j=signs), 1, "always")
        self.assertTrue(used)
        self.assertTrue(torch.equal(model.vec[:2], self.net.vec[:2]))
        self.assertTrue(torch.equal(model.vec[2], self.net.vec[1]))

    def test_read(self):
        w, r = t.h.inputs(self.d, self.net.law)
        raw = t.h.raw(self.d, w, r, self.net.vec, self.net.cov)
        t.h.verify(t.read(self.d, self.net)[2], raw)
