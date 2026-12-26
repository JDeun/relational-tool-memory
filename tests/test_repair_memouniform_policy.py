import unittest

import numpy as np
import rtm_repair_memouniform_policy as p


class TestBoundary(unittest.TestCase):
    def test_exact(self):
        x, d, k, n = p.cutoff(np.array([1, 3, 3, 2]), np.array([3, 2, 2, 1]))
        np.testing.assert_array_equal(x / d, [0, 0.5, 0.5, 0])
        self.assertEqual((k, n, d), (3, 2, 4))

    def test_checks(self):
        z = p.policy({"action": np.zeros((5, 256, 256, 4))})
        self.assertEqual(
            4 * int(z["numerator"] @ z["null"]), int(z["denominator"]) * 16**4
        )
        x = np.zeros(256)
        x[1] = 1
        with self.assertRaises(ValueError):
            p.monotone(x)

    def test_bad(self):
        with self.assertRaises(ValueError):
            p.cutoff(np.array([1]), np.array([2]))
