import unittest

import numpy as np
import rtm_repair_memointentvalue_policy as p


class Changed(unittest.TestCase):
    def test_invariance(self):
        a = np.zeros((2, 4, 1024, 2, 8), np.int8)
        a[:, 2:, 0, 0, 0] = 1
        b = -np.ones((2, 64, 2, 2, 2, 6), np.int8)
        y = p.policy({"vote": a}, {"order": b})["order"]
        self.assertEqual(y.shape, (2, 64, 2, 2, 2, 8, 3, 3, 2))
        np.testing.assert_array_equal(y[:, 0, 0, :, :, 0, :, 2, 0], 1)
        np.testing.assert_array_equal(y[:, 0, 0, :, :, 1, :, 2, 0], -1)
        np.testing.assert_array_equal(y[..., 2, 1], -1)
        np.testing.assert_array_equal(y[..., 1, 1], 0)
        a[0, 1, 0, 0, 0] = -1
        with self.assertRaises(AssertionError):
            p.policy({"vote": a}, {"order": b})
