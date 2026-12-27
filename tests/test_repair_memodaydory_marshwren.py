import unittest

import rtm_repair_memodaydory_marshwren as m
import torch


class Residual(unittest.TestCase):
    def test_direct(self):
        rng = torch.Generator().manual_seed(934572)
        cfg, w, _ = m.a.fixture(934573, rows=1, length=2)
        net = m.a.Dory(cfg, w, m.a.recurrent)
        x = torch.randn(32, 2, 8, generator=rng, dtype=m.D)
        mu = torch.linspace(-1, 1, 32, dtype=m.D)
        k = mu / 2
        for g in ([0.0, 0.0], [0.35, 0.25], [1.0, 1.0]):
            for dim in (2, 8):
                gates = torch.tensor(g, dtype=m.D)
                v = torch.randn(dim, 8, generator=rng, dtype=m.D)
                out = m.score(net, x, k, mu, v, gates)[2]
                ref = m.explicit(net, x, k, mu, v, gates)
                self.assertTrue(torch.allclose(out, ref, atol=1e-12, rtol=0))
                if g == [0.0, 0.0]:
                    self.assertTrue(torch.allclose(out, k + mu * m.train.score(x, v)))
