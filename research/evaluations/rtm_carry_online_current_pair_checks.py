"""The two-outcome tilt is centered even when the bit probabilities are skewed."""

import unittest

import rtm_carry_online_current_pair as pair
import torch


class PairTests(unittest.TestCase):
    def test_center(self):
        s = torch.tensor([[1.0, 2.0], [-3.0, 5.0], [1.0, 1.0]], dtype=torch.float64)
        q = torch.tensor([0.92, 0.02, 0.5], dtype=s.dtype)
        v = pair.tilt(s, q)
        reverse = pair.tilt(s.flip(-1), 1 - q)
        torch.testing.assert_close(
            v * (1 - q) + reverse * q, torch.zeros_like(q), rtol=0, atol=1e-15
        )
        torch.testing.assert_close(v, pair.tilt(s + 40, q), rtol=0, atol=1e-15)
        self.assertLess(v[0], 0)
        self.assertEqual(float(v[-1]), 0.0)

    def test_last_only(self):
        s = torch.tensor(
            [[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float64, requires_grad=True
        )
        q = s.new_tensor([[0.25, 0.6]])
        count = torch.tensor([[0, 1, 1, 2]])
        m = s.new_full(count.shape, 0.25)
        h = s.new_full(count.shape, 0.15)
        p = s.new_full(count.shape, 0.45)
        pred = pair.project(s, q, count, m, h, p)
        self.assertEqual(pred[0, 0], p[0, 0])
        self.assertGreater(pred[0, 1], p[0, 1])
        self.assertEqual(pred[0, 1], pred[0, 2])
        self.assertLess(pred[0, 3], p[0, 3])
        pred[0, 1].backward()
        self.assertEqual(s.grad[0, 1].abs().sum(), 0.0)
        self.assertGreater(s.grad[0, 0, 0], 0.0)
        self.assertEqual(s.grad[0, 0, 0], -s.grad[0, 0, 1])
