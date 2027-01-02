import unittest

import numpy as np
from rtm_repair_memooriginuse_policy import states


class Grid(unittest.TestCase):
    def test_budgets(self):
        a = np.zeros((2, 1024, 8, 6), int)
        a[1] = 2
        x = states({"pre": a, "paths": a + 1, "obs": np.tile([1, 0], (1024, 8, 1))})
        np.testing.assert_array_equal(x[0, 0], np.r_[np.repeat(np.arange(4), 6), 2])
