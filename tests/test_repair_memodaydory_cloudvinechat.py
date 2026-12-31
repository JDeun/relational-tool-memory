import unittest

import rtm_repair_memodaydory_cloudvinechat as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(362366001, 362366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        r = torch.tensor([0.25, 0.75], dtype=torch.float64).reshape(1, 1, 1, 2, 1)
        for sign in (-1.0, 0.0, 1.0):
            g = r.new_full((1, 1, 1), sign)
            new = own.shift(r, g)
            self.assertTrue(torch.equal(new, own.shift(r, g, True)))
            self.assertAlmostEqual(new.sum().item(), 1.0)
            self.assertAlmostEqual((new - r).sum().item(), 0.0)
            self.assertTrue(new.min() >= 0.0)
            self.assertAlmostEqual(new.flatten()[-1].item(), 0.75 + sign * 0.09375)
