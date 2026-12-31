import unittest

import numpy as np
import rtm_repair_memodaydory_hillsagelark as r
import torch


class Local(unittest.TestCase):
    def test_kernel(self):
        b = np.arange(1.0, 161.0).reshape(4, 2, 10, 2)
        b /= b.sum()
        obs = np.linspace(0.05, 0.95, 160).reshape(b.shape)
        rho = np.linspace(0.0, 1.0, 20).reshape(2, 10)
        c = torch.arange(12, dtype=torch.float64).reshape(4, 3) / 10
        g = np.array([-0.12, 0.02, 0.23])
        actual = r.transport(b, rho, obs, -1.0, c, g)
        ref = r.matrix(b, rho, obs, -1.0, c, g)
        expect = r.step(
            *(torch.from_numpy(a[None]) for a in (b, rho, obs)),
            torch.tensor([-1.0], dtype=torch.float64),
            c,
            torch.from_numpy(g),
            "local",
        )[0]
        np.testing.assert_allclose(actual, expect[0].numpy(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-12)

    def test_full(self):
        seed = 293166001
        coef = r.m.fit(seed + 50000, 1)[1]
        models = r.learn(seed + 60000, coef, 1)
        z = r.run(seed, 5, "return", True, coef, True, models)
        self.assertEqual(len(models), 3)
        self.assertEqual(z["scores"]["direct"], z["scores"]["memory"])
