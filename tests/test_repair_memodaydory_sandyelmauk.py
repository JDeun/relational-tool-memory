import unittest

import rtm_repair_memodaydory_sandyelmauk as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(368166001, 368166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        s = torch.zeros((1, 2, 2, 9), dtype=torch.float64)
        s[..., 1] = 0.25
        s[..., 0] = 0.125
        prior = torch.zeros(1, 2, 2, dtype=torch.long)
        policy = own.Watch("stick")
        self.assertTrue(torch.equal(policy.choose(s, s, prior), prior))
        s[..., 0] -= 2.0e-12
        self.assertTrue(torch.equal(policy.choose(s, s, prior), prior + 1))
