import unittest

import rtm_repair_memodaydory_tidebirchowl as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(364166001, 364166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        r = torch.tensor([0.8, 0.2], dtype=torch.float64).reshape(1, 1, 2, 1)
        v = r.flip(2)
        obs = r.new_tensor([0.3, 0.6]).reshape_as(r)
        p = r.new_tensor(0.25)
        for k in (-4.0, 0.0, 4.0):
            a = own.components(r, v, obs, p, k)
            b = own.components(r, v, obs, p, k, True)
            exact = (r * 0.75 + v * 0.25) * obs
            self.assertTrue(torch.allclose(a, b, rtol=0, atol=1.0e-14))
            self.assertAlmostEqual(a.sum().item(), exact.sum().item())
            if k == 0:
                self.assertTrue(torch.allclose(a, exact))
            else:
                self.assertGreater(k * (a[0, 0, 1, 0] - exact[0, 0, 1, 0]).item(), 0.0)
        self.assertEqual(own.components(r, v, obs * 0, p, 1.0).sum().item(), 0.0)
