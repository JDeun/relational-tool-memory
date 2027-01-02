import unittest

import numpy as np
import rtm_carry_online_budget_order_trust as a
import torch


class OrderTest(unittest.TestCase):
    def setUp(self):
        self.z = torch.tensor([[0.1, 0.4], [0.6, 0.8], [0.5, 0.9]], dtype=torch.float64)
        self.x = torch.zeros(2, 43, dtype=torch.float64)
        self.x[0, 1] = self.x[1, 3] = self.x[1, 5] = 1
        self.x[:, 7] = torch.tensor([0.5, 0.6])
        self.x[:, 9] = torch.tensor([-0.3, 0.1])
        self.obs = a.context(self.x)

    def test_mass(self):
        rng = np.random.default_rng(16)
        p = rng.random((3, 4, 3))
        m = rng.integers(0, 3, p.shape)
        gain = rng.random((3, 2, 3, 4))
        for rate in (0, 0.01, 0.1, 1):
            w = a.mass(p, m, rate)
            expected, _ = a.partial.corrected(gain, p, m, rate)
            np.testing.assert_allclose(
                np.einsum("ijr,rmij->mij", w, gain), expected, atol=1e-14, rtol=0
            )

    def test_gate(self):
        keys, avg = a.features(self.obs, self.z)
        self.assertEqual(keys.tolist(), [[1, 22], [0, 23], [0, 23]])
        for weight in (0, 0.5, 1):
            g = a.OrderTrust(np.stack([np.ones(24), np.full(24, weight)]))
            val = g(self.obs, self.z)
            torch.testing.assert_close(val, weight * self.z + (1 - weight) * avg)
        torch.testing.assert_close(
            a.OrderTrust(np.zeros((2, 24)))(self.obs, self.z), avg.expand_as(self.z)
        )

    def test_equivariance(self):
        gate = a.OrderTrust(np.stack([np.ones(24), np.linspace(-1, 2, 24)]))
        z = self.z.requires_grad_()
        v = gate(self.obs, z)
        v.sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.x[:, 11:] = 42
        torch.testing.assert_close(gate(a.context(self.x), z.roll(1, 0)), v.roll(1, 0))
        self.x[:, 1:4] = 0
        with self.assertRaises(ValueError):
            a.context(self.x)
        with self.assertRaises(ValueError):
            a.features(self.obs, z + 1)

    def test_loss_before_averaging(self):
        shape = (256, 9, 64)
        y = np.zeros((256, 64))
        ix = (np.zeros(1, dtype=int),) * 3
        pred = np.zeros((3, 2, 1))
        pred[:, -1] = 1
        scores = a.aggregate(pred, ix, y, np.zeros(shape), 0)
        np.testing.assert_allclose(scores[:, 0, 0, 0], -0.5 / 64)
