import unittest

import rtm_repair_memodaydory_fircrestauk as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(352166001, 352166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        v = torch.tensor([0.25, 0.75], dtype=torch.float64)
        f = torch.tensor([0.3, 0.5], dtype=v.dtype)
        out = own.move(v, f)
        self.assertTrue(torch.allclose(out, torch.tensor([0.55, 0.45], dtype=v.dtype)))
        self.assertAlmostEqual(float(out.sum()), 1.0)
        self.assertTrue(torch.allclose(own.shift(f, 0 * f), f))
