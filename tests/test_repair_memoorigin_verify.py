import unittest

import numpy as np
from rtm_repair_memoorigin_verify import gain


class Gain(unittest.TestCase):
    def test_reselect(self):
        x = np.array([[2, 1, 3, 0, 0, 0], [1, 4, 2, 1, 1, 1]])
        np.testing.assert_array_equal(gain(x), [-1, 1])
