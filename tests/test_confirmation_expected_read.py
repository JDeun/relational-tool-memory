import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_expected_read as s
import torch


class ExpectedRead(unittest.TestCase):
    def test_arrival(self):
        steps = np.arange(7)[None].copy()
        steps[:, 6] = 9
        q = np.full((2, 2, 1, 9), 0.3)
        q[1] = 0.7
        idx = np.zeros(3, dtype=int)

        def f(k):
            return s.current(q, steps, 1, idx, idx, k)

        np.testing.assert_allclose(f(np.array([7, 8, 9])), [0.3, 0.3, 0.7])
        with self.assertRaises(ValueError):
            f(np.array([6, 7, 8]))

    def test_common_fixed_and_full_reproduction(self):
        x = torch.randn(3, 4, 107, dtype=torch.float64)
        x[..., 91:] = ((x[..., 75:91] - x[..., 59:75]) * 100).tanh()
        q = torch.tensor([0.0, 1.0, 0.2, 0.6], dtype=x.dtype)
        y = s.blend(x, q)
        self.assertTrue(torch.equal(y[..., :59], x[..., :59]))
        self.assertTrue(torch.equal(y[..., 75:91], x[..., 75:91]))
        self.assertTrue(torch.equal(y[:, 1], x[:, 1]))
        self.assertTrue(torch.equal(y[:, 0, 59:75], x[:, 0, 75:91]))
        self.assertFalse(y[:, 0, 91:].any())
        with self.assertRaises(ValueError):
            s.blend(x, q + 1)
