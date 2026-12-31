import unittest

import rtm_repair_memodaydory_mintrockauk as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(364366001, 364366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        r = (
            torch.eye(10, dtype=torch.float64)
            .reshape(10, 1, 10, 1)
            .expand(-1, 2, -1, 2)
        )
        l = torch.ones((10, 9, 2, 2), dtype=r.dtype) / 36
        f = torch.linspace(0.05, 0.95, 360, dtype=r.dtype).reshape_as(l)

        def shift(x):
            return 0.9 * x + 0.1 * own.state.neighbor(x)

        a, b = own.state.transport(l, shift(r), f)
        c, d = own.state.transport(l, r, f)
        self.assertTrue(torch.equal(a, c))
        self.assertTrue(torch.allclose(b, shift(d), atol=1e-14, rtol=0.0))
