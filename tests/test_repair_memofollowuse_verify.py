import unittest

import numpy as np
from rtm_repair_memofollowuse_verify import actual


class Truth(unittest.TestCase):
    def test_main_and_other(self):
        x = actual(np.tile([2, 3], (8, 1)), np.arange(8))
        np.testing.assert_array_equal(x[::2, :, 0], [[0, 0], [1, 1], [0, 1], [0, 1]])
        np.testing.assert_array_equal(x[0, :, 1], True)
        np.testing.assert_array_equal(x[1::2], ~x[::2])
