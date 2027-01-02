import unittest

import rtm_repair_memodaydory_cloudsprucelark as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(386166001, 386166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Optional()
        p.cut = [0.5, 0.2, 0.1, 0.0, -0.5, 1.0, 0.0, 0.0]
        g = own.Timing(p, "updated", 3)
        ids = torch.arange(3)
        z = torch.tensor([0.8, 0.3, 0.4], dtype=torch.float64)
        u = z.new_tensor([0.9, 0.7, 0.2])
        x, _ = g.rates(16, ids, z, z, z, z)
        y, _ = g.rates(17, ids, u, z, z, z)
        self.assertEqual(x.tolist(), [0.2, 0.0, 0.0])
        self.assertEqual(y.tolist(), [0.0, 0.2, 0.0])
        self.assertEqual([own.digit(path, 0, 0.2) for path in g.log], [0, 1, 2])
