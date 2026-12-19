import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_retain as m
import torch


class RetainTest(unittest.TestCase):
    def test_join(self):
        a = torch.arange(108).reshape(2, 54)
        b = a.clone()
        b[:, 6:] += 200
        out = m.join(a, b)
        self.assertTrue(torch.equal(out[:, :54], a))
        self.assertTrue(torch.equal(out[:, 54:], b[:, 6:]))
        b[:, 1] += 1
        with self.assertRaises(ValueError):
            m.join(a, b)

    def test_frozen(self):
        x = torch.zeros(2, 102, dtype=torch.float64)
        x[:, 1] = 1
        y = x.clone()
        y[:, 60] = 1
        beta = torch.zeros(6, 102, dtype=x.dtype)
        beta[0, 1] = 0.2
        beta[0, 60] = 0.3
        beta[5, 1] = 0.1
        it = iter((2, j, x if j == 5 else y) for j in range(6))
        out = list(m.predictions(it, 2, np.zeros(2), beta))
        np.testing.assert_allclose(np.array(out)[[0, 5, 6], 0], [0.5, 0.1, 0.2])

    def test_holdout_and_duplicate(self):
        rng = np.random.default_rng(5518)
        stats = np.zeros((4, 6, 102, 103))
        z = rng.normal(size=(200, 54))
        y = rng.normal(size=200)
        for j, extra in [(4, z[:, 6:]), (5, np.zeros_like(z[:, 6:]))]:
            x = np.hstack((z, extra))
            stats[0, j] = x.T @ np.column_stack((x, y))
        stats[2] = np.nan
        beta = m.solve(stats, 2)
        np.testing.assert_allclose(beta[4, 6:54], beta[4, 54:], rtol=0, atol=1e-11)
        np.testing.assert_allclose(
            beta[5, :54],
            np.linalg.solve(z.T @ z + np.eye(54) * 0.05, z.T @ y),
            rtol=0,
            atol=1e-11,
        )
        with self.assertRaises(ValueError):
            m.solve(stats, 1)
