import unittest

import rtm_repair_memodaydory_elmrockcanary as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(394566001, 394566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Selective()
        x = torch.tensor([0.0, 0.25, 0.5], dtype=torch.float64)
        info = torch.stack([1 + x, 1 - x, x, x], 1)
        now = torch.full((3, 2), 0.5, dtype=x.dtype)
        factor = now.new_tensor([[0.75, 1.25]]).expand_as(now)
        self.assertEqual(
            p.rate("above3", x, None, now, factor, info).tolist(), [0.0, 1.0, 1.0]
        )
        self.assertEqual(
            p.rate("below3", x, None, now, factor, info).tolist(), [1.0, 0.0, 0.0]
        )
        self.assertEqual(len(set(p.rules())), 20)
        p.index = 14
        p.direct_index = 2
        p.constant = 1
        self.assertEqual(p.controls()["other_side"][1], "above2")
        self.assertEqual(p.controls()["rate_control"][1], 3)
