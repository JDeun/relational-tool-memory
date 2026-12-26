import unittest

import rtm_repair_memodaydory_regulus as r
import torch


class TestAnchor(unittest.TestCase):
    def setUp(self):
        self.ctx = r.context(24, r.u.bits()[[0, 1, 128, 255]])

    def test_anchor(self):
        expected = [1 / 14, 49 / 86, 1 / 14, 49 / 86]
        for a, b in zip(self.ctx.odds.sigmoid().tolist(), expected, strict=True):
            self.assertAlmostEqual(a, b)

    def test_removal(self):
        for k, s in r.DIMS.items():
            self.assertTrue(
                bool(
                    (r.correction(self.ctx, torch.zeros(s, dtype=r.u.DT), k) == 0).all()
                )
            )

    def test_read(self):
        c = self.ctx
        out = r.g.cache.finish(c.net, c.mem.previous, c.mem.slot)
        torch.testing.assert_close(out, c.first, atol=1e-12, rtol=0)

    def test_rank_one(self):
        t = torch.arange(72, dtype=r.u.DT) / 100
        m = r.correction(self.ctx, t, "matrix")
        d = r.correction(self.ctx, t, "exact")
        torch.testing.assert_close(m, d, atol=1e-12, rtol=0)

    def test_direct_start(self):
        t = torch.zeros(9, dtype=r.u.DT)
        t[0] = 1
        self.assertEqual(r.correction(self.ctx, t, "linear").tolist(), [-1, -1, 1, 1])
