import unittest

import rtm_repair_memodaydory_cinnamonhilldove as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(384366001, 384366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Wide()
        p.cut = [0.5, 0.2, 0.1, 0.0, -0.5, 1.0, 0.0, 0.0]
        t = own.base.Timing(p, "updated", 2)
        idx = torch.arange(2)
        z = torch.tensor([0.9, 0.4], dtype=torch.float64)
        a, _ = t.rates(16, idx, z, z, z, z)
        b, _ = t.rates(17, idx, z, z, z, z)
        end, _ = t.rates(18, idx, z, z, z, z)
        self.assertEqual(a.tolist(), [0.6, 0.0])
        self.assertEqual(b.tolist(), [0.0, 0.6])
        self.assertEqual(end.tolist(), [0.1, 0.1])
