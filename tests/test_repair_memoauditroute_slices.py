import unittest

import numpy as np
from rtm_repair_memoauditroute_slices import compare, phases


class Diagnostics(unittest.TestCase):
    def test_group(self):
        a = np.zeros((2, 128, 2, 8, 33), bool)
        a[:, 0, :, 0:4, 7] = True
        a[:, 1, :, 1:5, 7] = True
        a[:, 2, :, 1, 0] = True
        result = compare(
            a,
            np.zeros((2, 128), int),
            np.zeros((128, 8), int),
            np.tile(np.arange(8) > 0, (2, 128, 1)),
        )
        np.testing.assert_equal(result[0], [[1, 1, 1, 0], [127, 1, 1, 1]])

    def test_switch(self):
        state = np.tile(np.arange(32) > 15, (32, 1)).astype(int)
        drift, quality, usage = phases(
            state, np.full((2, 8192, 5, 26), 7), np.zeros((32, 32, 5), int)
        )
        np.testing.assert_equal(drift[0, :, 0], [32 * 8 * 7, 32 * 30 * 8 * 7])
        np.testing.assert_equal(quality.sum(1), 8192 * 7)
        self.assertEqual(usage.sum(), 1024)
