import unittest

import numpy as np
import rtm_carry_online_budget_stream_check_value_ignore as m


class Ignore(unittest.TestCase):
    def test_paid(self):
        paid, use = m.actions(
            np.array([0.0, 1.0]), np.array([0.5, 0.5]), np.array([True, False])
        )
        np.testing.assert_array_equal(paid[:, 0], paid[:, 1])
        np.testing.assert_array_equal(use[0, 0], 0)
        np.testing.assert_array_equal(use[1, 0], use[1, 1])
        np.testing.assert_array_equal(use[:, -1], 0)

    def test_harm_and_gain(self):
        w = np.zeros((1, 1, 1, 2, 6))
        w[..., 0] = 1
        y = np.array([2.0, -4.0, -1.0, -3.0]).reshape(1, 1, 1, 1, 1, 4)
        v, g, parts, n, e = m.measure(y, w, np.zeros(w.shape[:-1]))
        np.testing.assert_array_equal(parts.ravel() * 2048 * 128, [2, 6])
        self.assertEqual(v.ravel()[0], 0)
        np.testing.assert_array_equal(v, g)
        self.assertEqual(n.item(), 2)
        self.assertEqual(e, 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            m.actions(np.array([1.1]), np.zeros(1), np.ones(1, bool))
