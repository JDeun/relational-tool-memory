import unittest

import rtm_repair_memodaydory_maplewoodprinia as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(390166001, 390166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        u = torch.tensor([[0.2, 0.8]], dtype=torch.float64)
        a = torch.tensor([[[0.9, 0.1], [0.6, 0.4]]], dtype=u.dtype)
        panel = torch.eye(2, dtype=u.dtype)[None, None].expand(1, 2, 2, 2)
        v = own.propagate(u, (panel, a, a), torch.tensor([1]), own.Return(), [0.0, 0.8])
        self.assertAlmostEqual(float(v[0, 0, 1, 0]), 9 / 13)
        self.assertAlmostEqual(float(v[0, 1, 1, 0]), 97 / 249)
        self.assertAlmostEqual(float(v[0, 1, 0, 0]), 27 / 35)
