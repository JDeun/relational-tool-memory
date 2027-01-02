import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_scored as m


class TestScored(unittest.TestCase):
    def test_known_rate(self):
        c = np.tile([0, 0, 1, 1, 0, 2], (4, 3, 1))
        c[:, 2, 5] = 0
        y = np.tile([[1, 2], [1, 0], [1, 0]], (4, 1, 1))
        yes = np.tile([True, False, False], (4, 1))
        rate = np.array(m.LAMBDAS)
        loss, q, p = m.informed(c, yes, y, rate)
        np.testing.assert_array_equal(q, [[0, 0, 0]] + [[1, 1, 0]] * 3)
        np.testing.assert_allclose(p[-1], [[0, 1], [1 / 3, 0], [0, 0]])
        np.testing.assert_allclose(p[0], [[0.25, 0.25], [0.25, 0.25], [0, 0]])
        np.testing.assert_allclose(loss[-1], [0.06, 0.06 + 1 / 9, 0])
        np.testing.assert_allclose(loss[0], [0.625, 0.125, 0])
        np.testing.assert_allclose(p[1, 0], [0.3, 0.7])

    def test_gates(self):
        d = np.full((2, 3, 6), 0.001)
        ci = np.stack([d * 0.5, d * 1.5], -1)
        self.assertTrue(m.gates(d, ci).all())
        ci[1, 2, 3, 0] = 0
        d[0, 0, 5] = 0.00099
        d[..., 4] = -0.01
        self.assertFalse(m.gates(d, ci)[1, 2, 1])
        self.assertFalse(m.gates(d, ci)[0, 0, 0])
        self.assertTrue(m.gates(d, ci)[0, 2].all())

    def test_brier(self):
        c = np.tile([0, 1, 0, 1, 0, 2], (1, 1, 1))
        y = np.array([[[2, 0]]])
        p = np.array([0.2, 0.3]).reshape(1, 1, 1, 1, 1, 2)
        loss, b, top = m.score(p, np.ones(p.shape[:-1], bool), c, y)
        np.testing.assert_allclose(b, 0.73)
        np.testing.assert_allclose(loss, 0.79)
        np.testing.assert_allclose(top, 0.5)
