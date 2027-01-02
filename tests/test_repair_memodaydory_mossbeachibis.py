import unittest

import rtm_repair_memodaydory_mossbeachibis as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(360366001, 360366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
        g = torch.linspace(-1, 1, 5, dtype=p.dtype)
        w = own.change(p, g)
        self.assertTrue(torch.allclose(own.change(w, -g), p))
        self.assertTrue(torch.allclose(w[1:-1], (p[1:-1].logit() + g[1:-1]).sigmoid()))
        self.assertEqual(w[0].item(), 0.0)
        self.assertEqual(w[-1].item(), 1.0)
