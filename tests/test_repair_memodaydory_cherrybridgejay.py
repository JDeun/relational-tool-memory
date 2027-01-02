import unittest

import rtm_repair_memodaydory_cherrybridgejay as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(352766001, 352766002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        x = torch.arange(40, dtype=torch.float64).reshape(1, 2, 10, 2) / 40
        f = 0.1 + 0.7 * x
        u = own.redistribute(x, f, False)
        v = own.redistribute(x[:, None], f, True)
        self.assertTrue(torch.allclose(u, v[:, 0]))
        self.assertTrue(torch.allclose(u.sum(2), x.sum(2)))
        wrong = x - x * f + f * own.neighbor(x)
        self.assertFalse(torch.allclose(wrong, u))
