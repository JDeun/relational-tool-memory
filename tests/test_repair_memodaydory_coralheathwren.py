import unittest

import rtm_repair_memodaydory_coralheathwren as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(368566001, 368566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        x = torch.arange(140, dtype=torch.float64).reshape(2, 5, 14).sin().add(1.01)
        net = own.b.blocks.init(80)
        for h in (0, 1):
            u, v, a = own.axes(x, net, h)
            self.assertLess(own.slope_check(u, v, a), 1.0e-7)
            self.assertTrue((own.normalize(a).square().sum(-1) < 1).all())
        x[..., 4:8] = x[..., :4]
        self.assertEqual(int(own.axes(x, net, 1)[2].count_nonzero()), 0)
