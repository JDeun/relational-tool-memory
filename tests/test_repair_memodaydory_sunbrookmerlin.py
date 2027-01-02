import unittest

import rtm_repair_memodaydory_sunbrookmerlin as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(396366001, 396366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = torch.zeros((1, 2, 2, 2), dtype=torch.float64)
        p[0, :, 0, 0] = p.new_tensor([0.25, 0.75])
        g = p.new_tensor([[3.0, 1.0 / 3.0]])
        f = p.new_tensor([0.12, 0.72]).view(1, 2, 1, 1).expand_as(p)
        h = own.pressure(p, g, 0.1, p.new_full((1, 2, 1, 1), 0.5), f)
        torch.testing.assert_close(h, p.new_tensor([[-0.27, 0.0]]))
        policy = own.Oriented()
        for k, expected in ((2, h), (4, -h), (1, 0 * h)):
            torch.testing.assert_close(
                policy.bias(torch.tensor([k]), 3, torch.tensor([3]), h, None, None),
                expected,
            )
            torch.testing.assert_close(
                policy.bias(torch.tensor([k]), 2, torch.tensor([3]), h, None, None),
                0 * h,
            )
