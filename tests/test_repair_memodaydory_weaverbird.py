import unittest

import rtm_repair_memodaydory_weaverbird as t
import torch


class Learner(unittest.TestCase):
    def setUp(self):
        self.net = t.w.Model(
            torch.eye(8, dtype=t.D)[:3], torch.eye(8, dtype=t.D), t.w.BASE
        )
        p = torch.ones(2, dtype=t.D)
        x = torch.eye(8, dtype=t.D)[:4].reshape(2, 2, 8)
        self.d = t.m.Input(x, p, p[:, None].expand(-1, 3), p[:, None].expand(-1, 2))
        self.batch = t.w.Sample(self.d, p, x, p, p.bool())

    def test_equal(self):
        fit, diff = t.trust(self.net, self.batch, self.batch)
        self.assertEqual(diff, 0.0)
        self.assertIs(fit, self.net)

    def test_learn(self):
        net = t.Ensemble(self.net)
        p = net(self.d, self.net.law)
        self.assertEqual(tuple(p.shape), (5, 2))
        with torch.no_grad():
            t.h.verify(p[0], t.f.read(self.d, self.net)[2])
            t.h.verify(p[4], t.f.read(self.d, self.net, "late")[2])
        p.sum().backward()
        self.assertEqual(float(net.directions.grad[0, 0].norm()), 0.0)
        self.assertEqual(tuple(net.general(self.d.x[:, 0]).shape), (2, 5))
