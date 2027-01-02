import unittest

import numpy as np
import rtm_carry_online_budget_stream_matched as m
import torch


class MatchedTests(unittest.TestCase):
    def test_equal_gates_and_alone(self):
        rng = np.random.default_rng(5374)
        n = 7
        z = rng.random((3, 17, n))
        z[:, 0] = z[:, 10]
        use = np.arange(n) % 2 == 0
        y = rng.integers(2, size=n)
        g, err = m.paired(z, z, use, y)
        self.assertEqual(g.shape, (3, 19, n))
        np.testing.assert_array_equal(g[:, :7], g[:, 7:14])
        np.testing.assert_array_equal(g[:, 18], g[:, 16])
        self.assertLess(err, 1e-12)
        new = z.copy()
        new[:, 0] = new[:, 10] = 0.125
        g, err = m.paired(z, new, use, y)
        np.testing.assert_array_equal(g[:, 0, use], g[:, 7, use])
        np.testing.assert_allclose(g[:, -1], (z[:, 13] - y) ** 2 - (0.125 - y) ** 2)
        new[:, 11] = 0
        with self.assertRaises(AssertionError):
            m.paired(z, new, use, y)

    def test_old_gates_reconstruct_old_arms(self):
        rng = np.random.default_rng(5369)
        n = 9
        a = rng.random((3, 10, n))
        obs = [None] * 4
        obs[3] = np.zeros((n, 43))
        obs[3][:, 1] = 1
        ctx = m.prior.context(torch.from_numpy(obs[3]))
        gates = [m.prior.OrderTrust(rng.random((2, 24))) for _ in range(4)]
        prev = rng.random((3, 14, n))
        prev[:, 8:11] = m.prior.forecast(gates, ctx, a)[:, [0, 2, 3]]
        use = np.ones(n, dtype=bool)
        old = m.switch.predict(gates, obs, a, prev, (use, use, use, use))
        np.testing.assert_array_equal(m.predicted(gates, ctx, a, old), old)
