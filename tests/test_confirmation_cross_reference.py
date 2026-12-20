import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_cross_reference as s
import torch


class Calibration(unittest.TestCase):
    def test_use_all_logits(self):
        x = torch.tensor([1.0, -3.0, 1.0, 1.0], dtype=torch.float64).expand(512, 4)
        size, scale = s.calibration(x, np.array([1.0, 1.0, 2.0, 3.0, 4.0]))
        self.assertAlmostEqual(size, np.sqrt(3))
        np.testing.assert_allclose(scale, size / np.arange(1, 5))
        with self.assertRaises(AssertionError):
            s.calibration(x, np.array([2.0, 1.0, 2.0, 3.0, 4.0]))
