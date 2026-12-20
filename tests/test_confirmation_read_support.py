import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_read_support as m
import torch


class Modulation(unittest.TestCase):
    def test_extremes(self):
        z = torch.tensor([-1000.0, -np.log(2), 0.0, 900.0], dtype=torch.float64)
        torch.testing.assert_close(m.retention(z), z.new_tensor([0.0, 0.5, 1.0, 1.0]))
        before = torch.zeros((3, 4, 107), dtype=z.dtype)
        before[..., 75:91] = 0.02
        before[..., 91:] = torch.tanh(z.new_tensor(2))
        data = m.modulate(before, m.retention(z))
        self.assertFalse(data[:, 0].any())
        torch.testing.assert_close(
            data[:, 1, 75:91], torch.full_like(data[:, 1, 75:91], 0.01)
        )
        torch.testing.assert_close(
            data[:, 1, 91:], torch.ones_like(data[:, 1, 91:]).tanh()
        )
        self.assertTrue(torch.equal(data[:, 2:], before[:, 2:]))
        with self.assertRaises(ValueError):
            m.modulate(before, z)
        with self.assertRaises(ValueError):
            m.retention(z * torch.nan)

    def test_neutral(self):
        g = torch.Generator().manual_seed(5560)
        x = torch.randn((7, 3, 13, 107), generator=g, dtype=torch.float64)
        x[..., 91:] = ((x[..., 75:91] - x[..., 59:75]) * 100).tanh()
        x[5, ..., 59:] = 0
        coeff = torch.randn((7, 2, 107), generator=g, dtype=torch.float64)
        a, p, v = torch.rand((3, 3, 13), generator=g, dtype=torch.float64)
        trace = np.zeros((13, 4))
        out, _ = m.decisions(x, coeff, a, p[0], v[0], m.weights(trace))
        self.assertEqual(out.shape[0], len(m.NAMES))
        for start in (9, 18, 36):
            np.testing.assert_array_equal(out[:9], out[start : start + 9])
        ref, _ = m.m.predictions(x, coeff, a, p[0], v[0])
        np.testing.assert_array_equal(ref, out[36:])
