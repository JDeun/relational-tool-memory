import unittest

import rtm_repair_memodaydory_cloudberryauk as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(382166001, 382166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Surprise()
        p.cut = [0.2, 0.3, 0.1]
        g = own.Timing(p, "updated", 2)
        idx = torch.arange(2)
        z = torch.tensor([0.1, 0.1], dtype=torch.float64)
        d = torch.tensor([0.1, 0.5], dtype=z.dtype)
        a, b = g.rates(16, idx, z, d, d, z)
        c, _ = g.rates(17, idx, z, d, d, z)
        tail, _ = g.rates(18, idx, z, d, d, z)
        self.assertEqual(a.tolist(), [0.2, 0.0])
        self.assertEqual(b.tolist(), [0.1, 0.55])
        self.assertEqual(c.tolist(), [0.0, 0.2])
        self.assertEqual(tail.tolist(), [0.1, 0.1])
