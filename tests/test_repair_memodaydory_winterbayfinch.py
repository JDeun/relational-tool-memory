import unittest

import rtm_repair_memodaydory_winterbayfinch as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(396166001, 396166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Joint()
        p.weights = None
        test = own.Delayed(p, [(0,), (1,), (2,)])
        alpha = torch.tensor([0.25, 0.5, 0.75])
        now = torch.full((3, 2), 0.5)
        info = torch.zeros((3, 4))
        for j in range(3):
            result = test.rate(torch.full((3,), 3), alpha, None, now, 2 * now, info)
            torch.testing.assert_close(result, alpha * (torch.arange(3) <= j))
        p.matrix = own.np.zeros((2, 6, 20))
        self.assertEqual(p.decision([1.0] * 6)[1:], ([0, 0], [0, 0], [0, 0]))
