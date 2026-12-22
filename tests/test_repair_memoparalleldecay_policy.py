import unittest

import numpy as np
import rtm_repair_memoparalleldecay_policy as p


class Grid(unittest.TestCase):
    def test_shape(self):
        x = p.policy({"cost": np.array([17, 70]) / 256, "rates": p.RATES})
        a = x["action"].reshape(5, 5, 5, 4, 3, 2)
        np.testing.assert_array_equal(x["old"], np.repeat(p.GRID, 5))
        np.testing.assert_array_equal(x["current"], np.tile(p.GRID, 5))
        np.testing.assert_allclose(a.sum((-1, -2)), 1, rtol=0, atol=1e-14)
        for i in range(5):
            np.testing.assert_array_equal(a[:, i, :, 1], a[:, 0, :, 1])
        self.assertTrue(np.all(np.diff(a[:, :, :, 0, 0, 0], axis=1) >= -1e-14))

    def test_cost(self):
        with self.assertRaises(AssertionError):
            p.policy({"cost": np.array([17, 71]) / 256, "rates": p.RATES})
