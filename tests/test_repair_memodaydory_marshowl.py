import unittest

import rtm_repair_memodaydory_marshowl as m
import torch


class Cost(unittest.TestCase):
    def test_split(self):
        g, _, net, h = m.r.init(44309890)
        z = m.r.rand(g, 3, 8)
        w = m.r.rand(g, 4, 8)
        f = torch.zeros(3, 4, dtype=m.base.D)
        f[0] = 1000 * (w @ h)
        f[1] = 1.0e-5 * f[0] / f[0].norm()
        p = m.base.d.initial(z)
        out, cost = m.selective(net, z, p, f, w, h)
        self.assertEqual([cost[k] for k in ("zeros", "skipped", "fallback")], [1, 1, 1])
        self.assertTrue(torch.equal(out.sign(), m.read(net, z, p, f, w, h).sign()))
