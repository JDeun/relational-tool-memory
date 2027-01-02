import unittest

import numpy as np
import rtm_repair_memodaydory_harborkite as t
import torch


class Carry(unittest.TestCase):
    def test_suffix(self):
        r = np.random.default_rng(960329)
        hist = t.vec(r.normal(size=(8, 4, 18)))
        p = [t.vec(r.normal(size=v)) for v in [(8, 8), (18, 8), (8, 8), (18, 8)]]
        base = None, (None, None, t.vec(np.zeros((1, 3, 8))))
        path = t.states(base, hist, p, "direct")
        for cut in range(1, 4):
            self.assertTrue(
                torch.equal(
                    path[:, cut:],
                    t.states(base, hist[:, cut:], p, "direct", start=path[:, cut - 1]),
                )
            )
        self.assertTrue(torch.equal(path, t.states(base, hist, p, "output")))

    def test_expansion(self):
        net = t.f.core.v.b.init(960435)[0]
        base = t.f.backbone(net)
        for k in (1, 2):
            self.assertTrue(torch.equal(t.explicit(net, base[1][k - 1], k), base[1][k]))
        self.assertEqual(t.vec([1]).dtype, torch.float64)
