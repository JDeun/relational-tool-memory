import unittest

import numpy as np
import rtm_repair_memodaydory_limejay as t


class Events(unittest.TestCase):
    def test_cancel(self):
        shared = np.array([[True, False, True]])
        local = np.zeros((1, 4, 3), bool)
        local[:, 1] = shared
        f = t.direction(shared, local)
        np.testing.assert_array_equal(f[0, 1], [0, 0, 0])
        np.testing.assert_array_equal(f[0, 0], [1, 1, 0])

    def test_delay(self):
        b, _ = t.batch(np.random.default_rng(976512), 16, 4)
        a = b.past.arrived
        self.assertTrue(
            np.isin((a - np.tile(np.arange(1, 9), 64))[a > 0], [0, 2, 5]).all()
        )
        self.assertTrue((b.past.confirmed[a == 0] == -1).all())
