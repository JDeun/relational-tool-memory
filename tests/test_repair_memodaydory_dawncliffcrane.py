import unittest

import rtm_repair_memodaydory_dawncliffcrane as r
import torch


class Conditional(unittest.TestCase):
    def test_joint(self):
        self.assertEqual(len(r.SEEDS), 8)
        p = torch.tensor([[0.25, 0.75, 0.0, 1.0]], dtype=torch.float64)
        b = p.new_full(p.shape, 0.4)
        d = torch.cat((p * 0 - 0.5, p * 0 + 0.75), 1)
        m, c = r.conditional478(p, b, d, "live")
        r.close(m, 0.2 + 0.5 * p)
        r.close(c, 0.5 * p * (1 - p))
        u, v = r.rates478(p, m, c)
        r.close(u[:, :2], p.new_full((1, 2), 0.2))
        r.close(v[:, :2], p.new_full((1, 2), 0.7))
        r.close(r.conditional478(p, b, d, "center")[0], b)
        r.close(r.conditional478(p, b, d, "tied")[1], p * 0)
        e = torch.ones(1, 4, 4, dtype=p.dtype)
        r.close(r.observe478(e, p, m, c)[2], 0 * d)

    def test_repair(self):
        z = r.study(range(452566001, 452566002))
        self.assertLess(z["stream_error"], 1.0e-10)
        self.assertEqual(len(z["switch"]["split_restored"]), 20)
        self.assertEqual(len(z["switch"]["split_training"]), 6)
