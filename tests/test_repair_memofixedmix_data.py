import unittest

import numpy as np
from rtm_repair_memofixedmix_data import flips


class OnlyKeys(unittest.TestCase):
    def test_positions(self):
        table = flips(3)
        for i, f in enumerate(table):
            np.testing.assert_array_equal(f[f], np.arange(48))
            np.testing.assert_array_equal(f, np.arange(48) ^ (4 >> i))
            np.testing.assert_array_equal(f // 8, np.arange(48) // 8)
