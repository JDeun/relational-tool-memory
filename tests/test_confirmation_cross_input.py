import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_cross_input as s


class CrossInput(unittest.TestCase):
    def test_selection_and_future(self):
        x = np.array([1, 65, 33, 129])
        y = np.array([[0] * 4, [1] * 4])
        self.assertEqual(
            s.select(x, y, 6),
            [(0, 0, 0, 0, 2), (0, 1, 0, 1, 2), (1, 0, 0, 1, 0), (1, 0, 2, 1, 2)],
        )
        self.assertEqual(s.select(x ^ 128, y, 6), s.select(x, y, 6))
        y[1, 2] = 0
        with self.assertRaises(ValueError):
            s.select(x, y, 6)

    def test_controlled_experiences(self):
        x = np.arange(96.0).reshape(3, 2, 2, 8)
        x[:, 1, 0, [0, 7]] = x[:, 0, 0, [0, 7]]
        orig = x.copy()
        pairs = s.cross(x)
        np.testing.assert_array_equal(orig, x)
        self.assertFalse(pairs[..., 0, 1:4].any())
        for a in range(2):
            for b in range(2):
                np.testing.assert_array_equal(pairs[:, a, b, 0, 4:7], x[:, a, 0, 4:7])
                np.testing.assert_array_equal(pairs[:, a, b, 1], x[:, b, 1])

    def test_time_leakage_rejected(self):
        x = np.zeros((2, 2, 2, 8))
        x[:, 0, 0, 7] = 0.7
        with self.assertRaises(AssertionError):
            s.cross(x)

    def test_noncausal_first_check_rejected(self):
        with self.assertRaises(ValueError):
            s.select(np.array([4, 68]), np.array([[0, 1], [1, 1]]), 6)
