import unittest

import numpy as np
import rtm_repair_memointentcheck_policy as p


class Buy(unittest.TestCase):
    def test_locations(self):
        m = np.zeros((2, 64, 2, 2, 6))
        m[:, 0, :, 1] = -4
        order = p.priority(m)
        np.testing.assert_array_equal(order[:, 0, :, 1], -1)
        np.testing.assert_array_equal(order[:, 3, :, :, 1], 1)
        np.testing.assert_array_equal(order[:, 4:], 0)
        np.testing.assert_array_equal(order[:, 0, :, 0], 0)

    def test_restore(self):
        d = np.broadcast_to(["key", "out", "other"], (64, 2, 3)).copy()
        np.testing.assert_array_equal(p.recover(d, d[:, :, [0, 2, 1]])[0, 0], [1, 0])
        d[0, 0, 2] = "out"
        with self.assertRaises(ValueError):
            p.recover(d, d)
