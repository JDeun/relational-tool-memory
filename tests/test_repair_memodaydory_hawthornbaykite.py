import unittest

import rtm_repair_memodaydory_hawthornbaykite as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(374166001, 374166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        x = torch.eye(6, dtype=torch.float64)
        self.assertEqual(own.choice(x).tolist(), list(range(6)))
        q = x[0] * (7 / 16) + x[2] * (9 / 16)
        self.assertEqual(int(own.choice(q)), 0)
        masks = x.new_tensor(own.MASK)
        loss = (masks[:, None] - masks[None, :]).abs().sum(-1) + masks.sum(-1) / 8
        for i in range(19):
            t = own.normalize((torch.arange(6, dtype=x.dtype) + i).cos() + 1.2)
            expected = t @ loss
            torch.testing.assert_close(own.utility(t), expected[0] - expected)
            self.assertLess(float(expected[own.choice(t)] - expected.min()), 2.0e-12)
