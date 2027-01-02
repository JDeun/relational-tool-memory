import unittest

import rtm_repair_memodaydory_peachbayowl as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(356366001, 356366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        left = torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]], dtype=torch.float64
        )
        right = left.flip(1)
        x = torch.zeros((1, 2, 14), dtype=left.dtype)
        x[..., :4] = left
        x[..., 4:8] = right
        x[..., 10] = 0.5
        obj = own.Design()
        delta, weights = obj.terms(x, left, left, right)
        self.assertTrue(torch.equal(weights, torch.full_like(weights, 8.0)))
        self.assertTrue(torch.allclose(delta, torch.full_like(delta, 0.375)))
        zero, tied = obj.terms(x, left, left, left)
        self.assertEqual(float(zero.abs().max()), 0.0)
        self.assertEqual(float(tied.min()), 1.0)
