import unittest

import numpy as np
import rtm_repair_memodaydory_garnetthrush as t


class Scores(unittest.TestCase):
    def test_others(self):
        ev = np.zeros((8, 4, 2))
        ev[1, 0, 0] = 3
        x = t.context(ev)
        np.testing.assert_array_equal(x[1], [3, 0, 0, 0])
        np.testing.assert_array_equal(x[2], [0, 0, 1, 0])
        self.assertFalse(x[4:].any())

    def test_frozen(self):
        b = {"own": {"joint": [1, 2, 3], "old": [2, 3, 1]}}
        self.assertTrue(t.comparison([[b] * 5] * 8, "own", "old")["sign"][-1])
