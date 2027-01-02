import unittest

import numpy as np
from rtm_repair_memointentpair_verify import validate


class Restored(unittest.TestCase):
    def test_raw(self):
        a = np.ones((2, 9, 8))
        x = {"amountLogits": a, "selected": np.zeros(2, int), "generalMax": np.zeros(1)}
        y = {"restored": [True], "selected": [np.zeros(2, int)], "general": [True]}
        validate(x, y, 0)
        a[-1, 8, 1] = 2
        with self.assertRaises(AssertionError):
            validate(x, y, 0)
