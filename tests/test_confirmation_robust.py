import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_robust as f


class TestUtility(unittest.TestCase):
    def test_gain(self):
        p, q, s = np.random.default_rng(5493).random((3, 90))
        val = (1 - s) * (p**2 - q**2) + s * ((1 - p) ** 2 - (1 - q) ** 2)
        np.testing.assert_allclose(f.expected(p, q, s), val, atol=1e-15)

    def test_projection(self):
        p, q, u, v = np.random.default_rng(1).random((4, 100))
        d, a, z = f.policy(p, q, u, v, np.linspace(-1000, 1000, len(q)))
        grid = p + np.linspace(0, 1, 2001)[:, None] * (q - p)
        best = np.minimum(f.expected(p, grid, u), f.expected(p, grid, v)).max(0)
        tested = np.minimum(f.expected(p, p + d[-1], u), f.expected(p, p + d[-1], v))
        self.assertTrue((tested + 1e-14 >= best).all())
        self.assertLess(abs(tested - best).max(), 1e-6)
        np.testing.assert_array_equal(z, a[3] != a[2])
        self.assertTrue((tested >= -1e-14).all())

    def test_ties(self):
        p = np.full(10, 0.5)
        _, act, z = f.policy(p, p, p, p, p)
        self.assertTrue(act.all())
        self.assertFalse(z.any())
