import unittest

import rtm_carry_online_budget_confirmation_source_profile_live as live
import torch


class Reader:
    def features(self, z, kind):
        return z.flatten(1)


class TestProfileLive(unittest.TestCase):
    def test_unpack(self):
        p = torch.arange(545, dtype=torch.float64)
        a, b, c, d = live.unpack(p)
        self.assertEqual((a[0, 0], b[0, 0], c[0], d), (0, 256, 512, 544))
        with self.assertRaises(ValueError):
            live.unpack(p[:-1])

    def test_forward(self):
        x = torch.zeros(5, 32, 65, dtype=torch.float64)
        x[..., 32] = 1
        x[..., -1] = 0.625
        params = torch.zeros(5, 545, dtype=x.dtype)
        params[:, 256] = 1
        params[:, 513] = 1
        p, z, h = live.panel(Reader(), params, x.new_zeros((2, 32)), x.new_ones(2), x)
        self.assertEqual(p.shape, (5, 10, 32))
        self.assertTrue((p[:, 9] == 0.625).all())
        self.assertTrue((p[:, 0] > 0.5).all())
        self.assertTrue((p[:, [4, 6]] == 0.5).all())
        self.assertEqual(z.shape, (5, 5, 32, 8, 2))
        self.assertEqual(h.shape, (5, 9, 32, 16))

    def test_unbalanced_swap_changes_experience(self):
        # The input channel and r-change donor differ on four unweighted rows.
        import numpy as np

        x = np.zeros((4, 2, 5, 32, 65))
        x[[0, 2], 0, 2:4, :, 0] = np.arange(32)
        z = np.zeros((4, 2, 5, 5, 32, 8, 2))
        z[..., 0, :, 0, 0] = x[..., 0] * 0.01
        p = np.zeros((4, 2, 5, 10, 32))
        p[..., 0, :] = p[..., 7, :] = 1 / (1 + np.exp(-x[..., 0] * 0.1))
        coeff = torch.zeros(545, dtype=torch.float64)
        coeff[512] = 1
        args = (Reader(), live.unpack(coeff), x, z, p)
        live.check_transplant(*args)
        p[2, 0, 2, 7, 0] = p[2, 0, 2, 0, 2]
        with self.assertRaises(AssertionError):
            live.check_transplant(*args)
