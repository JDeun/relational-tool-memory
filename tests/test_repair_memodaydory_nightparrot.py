import unittest

import rtm_repair_memodaydory_nightparrot as r
import torch


class Contrast(unittest.TestCase):
    def test_hidden(self):
        cfg, w, _ = r.a.fixture(947931, rows=1, length=2)
        net = r.a.Dory(cfg, w, r.a.recurrent)
        z = torch.arange(64, dtype=r.D).reshape(4, 2, 8) / 64
        p = z[2]
        k = torch.tensor([1.0, 0.01, -0.04, -1.0], dtype=r.D)
        mu = torch.tensor([1.0, 0.9, -0.9, -1.0], dtype=r.D)
        mask, _, ans = r.route(net, z, p, k, mu)
        self.assertEqual(mask.tolist(), [False, True, True, False])
        self.assertTrue(
            torch.allclose(ans, r.direct(net, z, p, k, mu), rtol=0, atol=1e-12)
        )
        self.assertTrue(torch.equal(ans > 0, r.route(net, z, p, k, mu, False)[2] > 0))

    def test_absent(self):
        y = torch.ones(1, 2, dtype=r.D)
        self.assertTrue(
            torch.equal(r.posterior(y, y, y * 0, False), torch.ones(4, dtype=r.D) / 2)
        )
