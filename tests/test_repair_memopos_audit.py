import unittest

import numpy as np
from rtm_repair_memopos_audit import split


class SourceTest(unittest.TestCase):
    def test_counts(self):
        v = np.zeros((2, 32, 2, 2, 2, 2, 2, 16), np.int8)
        v[..., 0] = [1, -1]
        v[..., 1] = np.array([1, -1])[:, None]
        y = split(v)
        np.testing.assert_array_equal(y[0, :, :3], [[512, 256, 256], [256, 512, 256]])
        v[0, 1, 0, 1, 1, 0, 0, 0] = 0
        self.assertEqual(split(v)[0, 0, 0], 511.5)
        with self.assertRaises(ValueError):
            split(v[:1])
