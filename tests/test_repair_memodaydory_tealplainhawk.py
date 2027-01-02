import unittest

import rtm_repair_memodaydory_tealplainhawk as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(368366001, 368366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        x = torch.arange(140, dtype=torch.float64).reshape(2, 5, 14).sin().add(1.01)
        w = torch.linspace(-0.5, 0.6, 60, dtype=x.dtype, requires_grad=True)
        a, b = own.linear_read(x, w), own.history_read(x, w)
        for u, v in zip(a, b, strict=True):
            torch.testing.assert_close(u, v, rtol=0, atol=1.0e-12)
        u, v = [torch.autograd.grad(r[0].square().sum(), w)[0] for r in (a, b)]
        torch.testing.assert_close(u, v, rtol=0, atol=1.0e-12)
        self.assertEqual(int(a[0][:, 0].count_nonzero()), 0)
