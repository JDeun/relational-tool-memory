import unittest

import numpy as np
from rtm_repair_memoquotanow_score import contrasts


class Comparison(unittest.TestCase):
    def test_thresholds(self):
        c = np.zeros((2, 4, 2, 2, 6, 3))
        c[1, ..., 5, :] = 1
        c[1, ..., 5, 2] = 0.5
        recovery = np.zeros((2, 2, 6, 3))
        recovery[1, 1, 5] = [0.05, 0.049, 0.1]
        v = contrasts(c, recovery)
        np.testing.assert_array_equal(v["pass"], [True, False])
        np.testing.assert_array_equal(v["internal"], True)
        np.testing.assert_array_equal(v["delta"][2], [0.5, 0.5, 0, 0.5])
        np.testing.assert_array_equal(v["interval"][..., 1], v["delta"])
