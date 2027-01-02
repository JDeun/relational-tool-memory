import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_lead as m
import torch


class Lead(unittest.TestCase):
    def test_clipped(self):
        self.assertEqual(m.units(torch.tensor([-2.0, 0.25, 1.2]), 64), [0, 16, 64])

    def test_even(self):
        self.assertEqual(m.units(torch.tensor([0.5, 1.5, 2.5]) / 64, 64), [0, 2, 2])

    def test_calibrate(self):
        a = torch.zeros(4, 8, dtype=torch.float64)
        a[:2, 5] = 1
        a[:1, 6] = 1
        a[:, 2] = 1
        with patch.object(m, "N", 4), patch.object(m.torch, "rand", return_value=a):
            self.assertEqual(m.calibrate(11), ([0, 1024, 1024, 512, 512], 1))

    def test_constant(self):
        a = torch.ones(2, 8, dtype=torch.float64)
        with (
            patch.object(m, "N", 2),
            patch.object(m.torch, "rand", return_value=a),
            self.assertRaises(ArithmeticError),
        ):
            m.calibrate(42)
