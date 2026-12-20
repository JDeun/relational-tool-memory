import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_live as s
import torch


class Mock:
    def features(self, z, kind):
        return (z[..., 0] * z[..., 1]).repeat(1, 2)


class TestOrderLive(unittest.TestCase):
    def test_roles(self):
        x = torch.zeros(3, 2, 3)
        x[1, 1] = 1
        x[2, 0] = 1
        z = s.write(s.encode(x), s.initialize(31))
        torch.testing.assert_close(z[0, :, 0], z[2, :, 0], rtol=0, atol=1e-15)
        torch.testing.assert_close(z[0, :, 1], z[1, :, 1], rtol=0, atol=1e-15)
        self.assertFalse(torch.equal(z[0], z[1]))
        self.assertLessEqual(float(z.detach().abs().max()), 0.15)
        with self.assertRaises(ValueError):
            s.encode(x + 0.5)

    def test_mask(self):
        z = torch.ones(7, 8, 2, dtype=s.FP)
        self.assertEqual(tuple(s.features(Mock(), z, "direct").shape), (7, 16))
        self.assertEqual(float(s.features(Mock(), z, "main").abs().sum()), 0)

    def test_repair(self):
        c = torch.tensor(np.array(list(np.ndindex(2, 2, 2)))[:6], dtype=s.FP)
        c = torch.stack([torch.stack((a, b)) for a in c for b in c])
        x, z, h = s.predict(Mock(), c, [s.initialize(i) for i in range(5)])
        self.assertTrue(torch.equal(x[0], x[-1]))
        self.assertFalse(torch.equal(x[0], x[-2]))
        self.assertTrue(torch.equal(z[0], z[5]))
        self.assertEqual(float(h[5].abs().sum()), 0.0)
        self.assertEqual(float(h[6].abs().sum()), 0.0)
