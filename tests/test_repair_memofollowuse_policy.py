import unittest

import numpy as np
import rtm_repair_memofollowuse_policy as p


class Combine(unittest.TestCase):
    def test_order(self):
        b = np.array(
            [[[0, (i // 2) % 2, 1, 1 - i % 2, i // 4] for i in range(7, -1, -1)]]
        )
        np.testing.assert_array_equal(p.ordering(b), [np.arange(7, -1, -1)])
        with self.assertRaises(ValueError):
            p.ordering(b * 0)

    def test_covariance(self):
        data = np.tile(
            np.array([1, 0, 0, 1, 0, 1, 1, 0])[None, None, :, None], (2, 128, 1, 1)
        )
        mass = np.broadcast_to(
            np.array([[1.0, 0, 0, 0], [0.25] * 4, [0.5, 0, 0, 0.5]]), (1, 2, 6, 3, 4)
        )
        out = p.decisions(data, np.tile(np.arange(8), (128, 1)), np.array([63]), mass)
        np.testing.assert_array_equal(out[0, 0, 0, :, 0, :, 0], [[1, 0, 1], [0, 0, 0]])
