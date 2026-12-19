import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_increment as t


class TestIncrement(unittest.TestCase):
    def test_coupled_boundary(self):
        a = np.array([[2.0, 1, 0], [1, 2, 0], [0, 0, 3]])
        ans, error = t.solve(a, np.array([10.0, 3, -10]))
        np.testing.assert_allclose(ans, [2, 0.5, -2])
        self.assertLess(error, 1e-12)
        with self.assertRaises(ValueError):
            t.solve(-a, ans)

    def test_no_leak(self):
        ab = np.zeros((4, 2, 6, 3, 4))
        ab[3] = np.nan
        coef, _ = t.fold(ab, 3)
        np.testing.assert_allclose(coef, np.broadcast_to(t.START, coef.shape))
        with self.assertRaises(ValueError):
            t.fold(ab, 2)

    def test_intervention(self):
        gen = np.random.default_rng(5484)
        m, o, x = gen.random((3, 3, 10))
        p = gen.random(10)
        a, b, c = t.views(m, o, x, p)
        coef = np.ones((8, 3))
        coef[6:, 2] = 0
        out = t.deltas(a, b, c, coef)
        np.testing.assert_allclose(out[0], x - p + m - o)
        for n in (1, 6, 7):
            np.testing.assert_allclose(out[n], x - p)
        np.testing.assert_allclose((out[0] + out[2] + out[3]) / 3, out[4])
        np.testing.assert_allclose(out[4] + out[5] - out[1], out[0])
        np.testing.assert_allclose(t.views(o, o, x, p)[2], 0)
