import unittest

import numpy as np
from rtm_repair_memointentpair_policy import extra


class Direct(unittest.TestCase):
    def test_order_and_ties(self):
        x = np.zeros((2, 1024, 14))
        x[:, :, 9] = np.tile([1, -1, -1, 1], 256)
        x[1, :, 13] = -2 * x[1, :, 9]
        k = np.zeros((1536, 8), int)
        k[:, 7] = 1
        choice, _, _, d = extra(x, k)
        np.testing.assert_array_equal(choice[0], np.tile([0, 1, 1, 0], 256))
        np.testing.assert_array_equal(choice[1], 1 - choice[0])
        np.testing.assert_array_equal(d[:, :, 0], 6 + choice)
        np.testing.assert_array_equal(extra(x * 0, k)[0][0], np.tile([0, 1], 512))
