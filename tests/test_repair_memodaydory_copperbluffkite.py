import unittest

import rtm_repair_memodaydory_copperbluffkite as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(348366001, 348366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        yes, no = torch.eye(2, dtype=torch.float64)
        q = torch.tensor(0.5, dtype=yes.dtype)
        r = own.covariance(q, yes, no)
        self.assertEqual(r.square().sum().item(), 0.125)
        self.assertTrue(torch.equal(-r, own.covariance(q, no, yes)))
        self.assertTrue(torch.equal(own.covariance(q, yes, yes), torch.zeros_like(r)))
        self.assertEqual(own.budget([0.1, 0.2, 0.3, 0.4])[1], 3)
        self.assertEqual(own.budget([0.1, 0.1, 0.3, 0.3])[1], 2)
        self.assertEqual(own.budget([-0.1, 0, 0.2, 0.2])[1], 2)
