import unittest

import rtm_repair_memodaydory_flycatcher as t
import torch


class Limits(unittest.TestCase):
    def test_round(self):
        x = torch.tensor([-1e-15, 0.5, 1 + 1e-15], dtype=torch.float64)
        y = t.training_probability(x)
        self.assertEqual(y.tolist(), [1e-12, 0.5, 1 - 1e-12])

    def test_refuse(self):
        for p in (-0.001, float("nan"), 1.0001):
            with self.assertRaises(AssertionError):
                t.training_probability(torch.tensor([p], dtype=torch.float64))
