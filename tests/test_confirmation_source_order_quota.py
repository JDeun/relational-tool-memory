import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_quota as m


class TestQuota(unittest.TestCase):
    def test_quota(self):
        a = np.array([[1, 1, 1, 1, 0], [0, 0, 0, 0, 0]], bool)
        t = np.array([[4, 3, 0, 2, 1], [0, 1, 2, 3, 4]])
        p = np.ones((2, 5, 2))
        p[0, :, 0] = [0.8, 0.8, 0.7, 0.3, 0.9]
        ask, q = m.allocate(a, p, t)
        np.testing.assert_array_equal(q, [2, 0])
        np.testing.assert_array_equal(ask[0].T, [[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]])
        np.testing.assert_array_equal(ask[1], False)
        with self.assertRaises(AssertionError):
            m.allocate(a, p, np.zeros_like(t))

    def test_response_isolation(self):
        active = np.ones((1, 2), bool)
        h = np.zeros((1, 2), int)
        mask = np.array([0, 1], bool).reshape(1, 2, 1, 1, 1)
        post = m.forecast(active, h, active, mask, np.ones(mask.shape))
        np.testing.assert_array_equal(post.reshape(2, 2), [[0.25, 0.25], [1, 0]])
        np.testing.assert_array_equal(
            post[:, 0], m.forecast(active, h, ~active, mask, np.ones(mask.shape))[:, 0]
        )

    def test_batch_order(self):
        x = np.arange(m.scored.N * m.K).reshape(m.scored.N, m.K)
        a = m.batch(x)
        np.testing.assert_array_equal(a[11].reshape(4, -1), x[np.arange(4) * m.G + 11])

    def test_bootstrap_direction(self):
        v = np.ones((16, 2, 3, len(m.ARMS), 4))
        v[:, :, :, 0, 0] = 0.1
        v[:, :, :, 0, 2] = 0.2
        d, ci = m.bootstrap(v, 50)
        np.testing.assert_allclose(d[..., 0], 0.9)
        np.testing.assert_allclose(d[..., 1], -0.8)
        np.testing.assert_array_equal(m.gates(d, ci)[0, 0], [True, False, True])
