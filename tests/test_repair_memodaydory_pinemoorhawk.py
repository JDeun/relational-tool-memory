import unittest

import rtm_repair_memodaydory_pinemoorhawk as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(362166001, 362166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        a = torch.tensor(
            [[[0.2, 0.0, 0.3, 0.0], [0.1, 0.4, 0.0, 0.0]]], dtype=torch.float64
        )
        lo, hi = own.intervals(a)
        self.assertTrue((lo <= hi).all())
        self.assertTrue(torch.allclose(lo[0, 1:], a[0, 0, 1:]))
        self.assertTrue(torch.allclose(hi[0, 1:], a[0, 0, 1:]))
        law = torch.ones((1, 2, 4, 4), dtype=a.dtype) * 0.125
        self.assertTrue(
            torch.allclose(own.response(law, a, lo), own.response(law, a, hi))
        )
