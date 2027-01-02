import unittest

import numpy as np
from rtm_repair_memodriftjoint_policy import decisions


class TestConstraint(unittest.TestCase):
    def test_unordered(self):
        keys = np.zeros((32, 4, 2, 2, 8), int)
        keys[:, 1, :, :, 5] = 1
        keys[:, 2, :, :, 7] = 1
        keys[:, 3, :, :, [5, 7]] = 1
        keys = keys.reshape(512, 8)
        neural = np.zeros((2, 32, 4, 2, 8))
        old = np.full((2, 32, 4, 2, 19), 6)
        a = decisions(keys, old, neural)
        np.testing.assert_array_equal(
            a[0, 0, :, :, 19], [[6, 6], [6, 7], [6, 7], [6, 6]]
        )
        neural[:, :, :, 0] = 2
        b = decisions(keys, old, neural)
        np.testing.assert_array_equal(b[..., 19:], 13 - a[..., 19:])
        np.testing.assert_array_equal(b[..., :19], old)
        keys[3, 5] ^= 1
        with self.assertRaises(ValueError):
            decisions(keys, old, neural)
