import unittest

import numpy as np
import rtm_repair_commonflip_policy as p


class Calibrated(unittest.TestCase):
    def test_calibration(self):
        x = p.beliefs(p.C)
        np.testing.assert_array_equal(x[0, 0], x[0, 1])
        np.testing.assert_array_equal(x[-1, 0], x[-1, 2])
        np.testing.assert_array_equal(x[:, :, 1], 0)
        np.testing.assert_array_equal(x[:, :, 0], -x[:, :, 2])
        self.assertIn(0.625, x)
        self.assertIn(-0.25, x)

    def test_bad_rates(self):
        for c in [[0.51], [-0.1], [np.nan], [[0.1]]]:
            with self.assertRaises(ValueError):
                p.beliefs(np.asarray(c))

    def test_ties_and_strong_role(self):
        v = p.ideal(np.array([-0.9, -0.25, 0.0, 0.625, 0.9]))
        np.testing.assert_array_equal(v[:, 1, 0, 1, 0], [1, 0, -1, -1, -1])
        np.testing.assert_array_equal(v[:, 1, 1, 1, 0], [-1, -1, -1, 0, 1])
        np.testing.assert_array_equal(v[:, 1, :, 1, 1], 1)
        np.testing.assert_array_equal(v[:, 0, :, 1, 0], -1)
