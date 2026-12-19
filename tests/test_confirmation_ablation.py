import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_ablation as m
import torch


class AblationTest(unittest.TestCase):
    def test_freeze(self):
        self.assertEqual(m.freeze(list(range(7))), [0, 1, 0, 0, 0, 0, 6])
        with self.assertRaises(ValueError):
            m.freeze([0, 1])

    def test_change(self):
        x = np.zeros((4, 7, 6))
        y = x.copy()
        x[:, 2, 0] = 0.5
        y[:, 2, 0] = 3
        inp, fit, total, error = m.decompose(x, y)
        self.assertEqual(error, 0)
        np.testing.assert_array_equal(inp[:, 0, 0], 0.5)
        np.testing.assert_array_equal(fit[:, 0, 0], 2.5)
        np.testing.assert_array_equal(total[:, 0, 0], 3)
        y[:, 1, 0] = 0.1
        with self.assertRaises(AssertionError):
            m.decompose(x, y)

    def test_common(self):
        x = torch.ones(3, 1, 3, 12)
        z = x.clone()
        z[..., 6:] = 0
        records = [(0, 0, x.flatten(-2), None, None), (0, 2, z.flatten(-2), None, None)]
        self.assertEqual(len(list(m.checked(records))), 2)
        z[..., 5] = 0
        with self.assertRaises(ValueError):
            list(m.checked(records))
