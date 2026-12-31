import unittest

import rtm_repair_memodaydory_frostmarshdove as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(352566001, 352566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = torch.arange(40, dtype=torch.float64).reshape(1, 2, 10, 2)
        rate = torch.tensor([[0.1, 0.75]], dtype=p.dtype)
        v = own.redistribute(p, rate, False)
        u = own.redistribute(p[:, None], rate, True)
        self.assertTrue(torch.allclose(v, u[:, 0]))
        self.assertTrue(torch.allclose(v.sum(2), p.sum(2)))
        self.assertTrue(
            torch.allclose(own.Rule().rate(0 * rate, False), 0 * rate + 0.1)
        )
