import unittest

import rtm_repair_memodaydory_cloudgateibis as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(344366001, 344366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trace"]), 20)

    def test_control(self):
        u = torch.tensor([[[0.25, 0.25], [0.25, 0.25]]], dtype=torch.float64)
        v = torch.tensor([[[0.30, 0.25], [0.20, 0.25]]], dtype=torch.float64)
        s = own.change(u, v)
        self.assertGreater(float(s[0, 0, 0]), 0)
        self.assertLess(float(s[0, 1, 0]), 0)
        f = torch.full_like(u, 0.62)
        self.assertTrue(torch.equal(own.modify(f, s, 0), f))
        self.assertGreater(float(own.modify(f, s, 4)[0, 0, 0]), 0.62)
