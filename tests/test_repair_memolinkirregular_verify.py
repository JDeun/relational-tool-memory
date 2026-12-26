import unittest

import numpy as np
from rtm_repair_memolinkirregular_verify import segments


class Segments(unittest.TestCase):
    def test_odd_width(self):
        n, avg = segments(
            np.ones((8192, 5)), np.zeros(32, int), np.tile([63, 128, 195], (32, 1))
        )
        np.testing.assert_array_equal(n[0], [32 * 32, 32 * 33, 32 * 34, 32 * 31])
        np.testing.assert_array_equal(avg[1], 0)
        np.testing.assert_array_equal(avg[0], 1)
