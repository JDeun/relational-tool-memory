import unittest

import numpy as np
import rtm_repair_memodaydory_beechmartin as t


class Swap(unittest.TestCase):
    def test_units(self):
        a, b = t.swaps(np.random.default_rng(970416), 16)
        ids = np.arange(len(a))
        for v in (a, b):
            np.testing.assert_array_equal(v % 4, ids % 4)
            self.assertTrue(np.all(v != ids))
            self.assertTrue(np.all(np.diff(v.reshape(-1, 4), axis=1) == 1))
        np.testing.assert_array_equal(a // 64, ids // 64)
        self.assertTrue((b // 64 != ids // 64).any())
        x = np.arange(4 * len(a)).reshape(-1, 4)
        z = t.variants(x, a, b)
        np.testing.assert_array_equal(z["ownonly"][:, 2:], x[:, 2:])
