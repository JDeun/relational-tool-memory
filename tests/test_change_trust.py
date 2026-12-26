import unittest

import numpy as np
import rtm_carry_online_budget_change_trust as a
import torch


class ChangeTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.zeros(5, 43, dtype=torch.float64)
        self.x[:, 1] = 1
        self.x[:, 7] = 0.5
        self.x[:, 6] = torch.tensor([0.4, 0.5, 0.7, 0.5, 0.5], dtype=torch.float64)
        self.x[3, 6] += 5e-13
        self.x[4, 6] -= 5e-13
        self.fixed = torch.ones(5, dtype=torch.float64) * 0.5

    def test_boundaries(self):
        base, key = a.bins(self.x, self.fixed)
        self.assertEqual(key.tolist(), [2, 1, 0, 1, 1])
        x = self.x.clone()
        x[:, 11:] = 42
        x[:, 10] = 1
        b, k = a.bins(x, self.fixed)
        torch.testing.assert_close(k, key + 3)
        torch.testing.assert_close(b, base + 1)

    def test_moments(self):
        key = a.bins(self.x, self.fixed)[1]
        z = torch.rand(
            (3, 5), generator=torch.Generator().manual_seed(5314), dtype=torch.float64
        )
        y = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0], dtype=torch.float64)
        w = torch.ones_like(z) / 3
        stats = a.moments(key, 72, z, self.fixed, y, w)
        gate = a.ChangeTrust(stats)
        pred = gate(key, self.fixed, z)
        target = ((y - self.fixed) ** 2 - (y - pred) ** 2) * w
        rate = gate.rates
        torch.testing.assert_close(
            target.sum(), (rate * (2 * stats[1] - rate * stats[0])).sum()
        )
        torch.testing.assert_close(gate(key, self.fixed, z.roll(1, 0)), pred.roll(1, 0))
        with self.assertRaises(ValueError):
            a.moments(key, 72, z, self.fixed, y, -w)

    def test_shared_table(self):
        gates = [a.prior.OrderTrust(np.ones((2, 24)))] * 4
        raw = np.random.default_rng(5314).random((3, 10, 5))
        raw[:, 2] = raw[:, 0]
        obs = (None, None, None, self.x.numpy(), None, self.fixed.numpy())
        for v in (0.0, 1.0):
            rates = [
                a.ChangeTrust(torch.full((2, k), v, dtype=torch.float64))
                for k in (24, 72)
            ]
            out = a.forecast(obs, raw, rates, gates)
            np.testing.assert_allclose(out[:, 0], out[:, 1])
            np.testing.assert_allclose(out[:, 0], raw[:, 0] if v else 0.5)
            np.testing.assert_allclose(out[:, 11:14], raw[:, 5:8])
            np.testing.assert_allclose(out[:, 0], out[:, 6])
