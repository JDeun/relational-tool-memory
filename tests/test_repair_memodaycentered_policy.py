import unittest

import numpy as np
from rtm_repair_memodaycentered_policy import calibrate


class Calibration(unittest.TestCase):
    def test_opposite_domain_only(self):
        m = np.zeros((2, 64, 8, 2, 4))
        m[:, 32::2, :, 0] = 1
        m[:, 32::2, :, 1] = 3
        m[0, 0, 0, :, 0] = [2, 3]
        p = calibrate(m)
        np.testing.assert_array_equal(p["median"][:, 0, 0], 2)
        np.testing.assert_array_equal(p["median"][:, 0, 1], 0)
        np.testing.assert_array_equal(p["pred"][0, 0, 0, :, 0], [0, 1])
        m[:, :32] -= 8000
        q = calibrate(m)
        np.testing.assert_array_equal(p["median"][:, 0], q["median"][:, 0])
        np.testing.assert_array_equal(p["median"][:, 1] - 8000, q["median"][:, 1])
        m[0, 3] = np.nan
        with self.assertRaises(ValueError):
            calibrate(m)
