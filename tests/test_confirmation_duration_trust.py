import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_duration_trust as m


class Condition(unittest.TestCase):
    def test_complements(self):
        rng = np.random.default_rng(5479)
        x = rng.normal(size=(2, 4, 2, 2, 2, 2, 3, 12, 2))
        x[..., 0] = abs(x[..., 0])
        z = m.weights(x)
        np.testing.assert_array_equal(z[0, ..., 0, :], 1.0)
        np.testing.assert_array_equal(z[1, ..., 1, :], 1.0)
        np.testing.assert_array_equal(z[0, ..., 1, :], z[1, ..., 0, :])
        x[:, 3] *= 30
        np.testing.assert_array_equal(m.weights(x)[:, 3], z[:, 3])

    def test_ceiling(self):
        v = np.array([[0.0, 0.0], [1.0, -0.1], [2.0, 0.4], [2.0, 2.01]])
        np.testing.assert_array_equal(m.optimum(v), [1.0, 0.0, 0.2, 1.0])
        with self.assertRaises(ValueError):
            m.optimum(-v)

    def test_report(self):
        shape = (2, 4, 2, 2, 2, 2, 10, 3, 12, 2)
        x = np.zeros(shape)
        p = {"blocks": np.zeros((4, 2, 2, 2, 2, 4, 3, 4))}
        d = m.report(x, np.ones((4, 2, 6)), p)
        self.assertFalse(d["pass"])
        self.assertEqual(np.shape(d["oracleOnly"]), (2, 3))
