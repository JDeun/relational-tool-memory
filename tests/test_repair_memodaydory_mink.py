import unittest

import rtm_repair_memodaydory_mink as m
import torch


class SafeRadius(unittest.TestCase):
    def test_threshold(self):
        zero = torch.zeros(1, 2, 4, dtype=torch.double)
        a = torch.tensor([[1.0, 0.0]], dtype=torch.double)
        gap = torch.tensor([[float("inf"), 0.75]], dtype=torch.double)
        coeff = torch.tensor([[[0.0, 0.0], [1.0, 1.0]]], dtype=torch.double)
        r = m.solve(zero, a, gap, coeff, 1.0)
        self.assertLess(float(r), 0.75)
        self.assertGreater(float(r), 0.75 - 1e-8)

    def test_zero_gap(self):
        zero = torch.zeros(1, 2, 4, dtype=torch.double)
        a = torch.ones(1, 2, dtype=torch.double)
        self.assertEqual(float(m.solve(zero, a, a * 0, torch.ones(1, 2, 2), 1.0)), 0.0)
