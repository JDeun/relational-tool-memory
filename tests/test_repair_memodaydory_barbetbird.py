import unittest

import rtm_repair_memodaydory_barbetbird as t
import torch


class Bypass(unittest.TestCase):
    def test_neutral(self):
        g, _, net, h = t.r.init(10089)
        z = t.r.rand(g, 11, 8)
        w = t.r.rand(g, 4, 8)
        f = torch.zeros(11, 4, dtype=t.D)
        f[0] = 1000 * (w @ h)
        p = t.d.initial(z)
        out, cost = t.selective(net, z, p, f, w, h)
        self.assertEqual(cost["zeros"], 10)
        self.assertEqual(cost["skipped"], 1)
        self.assertTrue(torch.equal(out.sign(), t.read(net, z, p, f, w, h).sign()))

    def test_sign(self):
        state = ((3, 0), (0, 2), (0, 1), (0, 0))
        self.assertEqual(
            t.features(state, 1, 1), [-z for z in t.features(state, 1, -1)]
        )
