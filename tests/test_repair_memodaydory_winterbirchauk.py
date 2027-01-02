import unittest

import rtm_repair_memodaydory_winterbirchauk as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(354366001, 354366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        branch = torch.zeros((2, 2, 9, 2, 2), dtype=torch.float64)
        branch[0, 0, 1, 1, 0] = branch[0, 1, 2, 1, 0] = 0.5
        branch[1, 0, 0] = branch[1, 1, 0] = 0.125
        prior = branch.new_full((1, 9, 1, 1), 1 / 9)
        j = branch.sum(2).unsqueeze(3)
        k, extra, idx = own.select(branch, j, prior, "memory")
        self.assertEqual(idx.tolist(), [2, 0])
        pushed = own.restore(k, extra, idx) * branch.sum(2, keepdim=True)
        self.assertTrue(torch.equal(pushed, branch))
        self.assertTrue(torch.isfinite(k).all())
