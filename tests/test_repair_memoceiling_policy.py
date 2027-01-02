import unittest

import numpy as np
import rtm_repair_memoceiling_policy as p


class TestRule(unittest.TestCase):
    def test_boundary(self):
        np.testing.assert_array_equal(
            p.protected(np.array([4, 4, 2]), np.array([2, 2, 6])), [0.625, 0.625, 0]
        )
        np.testing.assert_array_equal(
            p.protected(np.array([4, 4]), np.array([4, 4])), [0.25, 0.25]
        )

    def test_ties(self):
        np.testing.assert_array_equal(
            p.action(np.array([1, 1, 1]), np.array([2, 3, 4])), [1, 0.25, 0]
        )

    def test_hide_old(self):
        w = np.tile(np.array([80**4 // 256] * 256, dtype=np.int64), (2, 1))
        w[0, 0] += w[0, -1] - 1
        w[0, -1] = 1
        a = p.policy(w)["action"]
        np.testing.assert_array_equal(a[2, :, :, 0], a[2, :, :, 1])
        np.testing.assert_array_equal(a[0, 0, :, 1:], a[-1, -1, :, 1:])

    def test_no_likelihood(self):
        with self.assertRaises(ValueError):
            p.protected(np.array([1, 0]), np.array([1, 1]))
