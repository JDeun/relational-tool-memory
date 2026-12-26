import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_temporal_input as t


class TemporalInput(unittest.TestCase):
    def test_cause_only_changes_and_mask(self):
        x = np.arange(64.0).reshape(2, 2, 2, 8)
        x[:, 1, 0, [0, 7]] = x[:, 0, 0, [0, 7]]
        orig = x.copy()
        y = t.mask(x)
        self.assertFalse(y[..., 1, [1, 5, 6]].any())
        self.assertFalse(y[..., 0, 1:4].any())
        np.testing.assert_array_equal(y[:, 1, 0, 0, 4:7], x[:, 1, 0, 4:7])
        np.testing.assert_array_equal(y[:, 1, 0, 1, 2:5], x[:, 0, 1, 2:5])
        np.testing.assert_array_equal(orig, x)

    def test_no_future_record(self):
        x = np.zeros((2, 1, 2, 2, 8))
        x[:, 0, 1, 0, 4] = 1
        steps = np.arange(8)[None]
        args = x, np.array([[0, 128]]), steps
        with self.assertRaises(ValueError):
            t.prefix_gap(*args, np.array([6]))
        self.assertEqual(t.prefix_gap(*args, np.array([7])), 0.0)
