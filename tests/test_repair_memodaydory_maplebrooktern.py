import unittest

import rtm_repair_memodaydory_maplebrooktern as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(356166001, 356166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        x = torch.full((2, 3, 14), 0.25, dtype=torch.float64)
        x[0, ..., 10] = 0.9
        x[1, ..., 10] = 0.1
        w = torch.zeros(60, dtype=x.dtype)
        w[10 * 4] = w[56] = 1
        w[0] = -2
        net = own.init(80)
        ix = own.choose(x, w)
        y, n = own.dispatch(x, net, ix)
        z, j, m = own.external(x, net, w)
        self.assertEqual(n, [3, 3])
        self.assertEqual(n, m)
        self.assertTrue(torch.equal(ix, j))
        self.assertLess(own.agree(y, z), 1e-10)
