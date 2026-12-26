import unittest

import numpy as np
from rtm_repair_memodayquota_policy import allocate


class Routing(unittest.TestCase):
    def test_matching(self):
        h = np.tile([2, 5, 2], (64, 2, 1))
        h[1:4, 1, 2] = 5
        h[4, :, 2] = 5
        flag = np.zeros(64, int)
        flag[:2] = 1
        plan = allocate(h, flag)
        np.testing.assert_array_equal(plan["uncertain"], np.arange(64) < 4)
        w = plan["weights"]
        np.testing.assert_array_equal(w.sum(-1), 1)
        np.testing.assert_array_equal(w[4:7].sum(1), w[7:].sum(1))
        np.testing.assert_array_equal(w[4:7, :4, 0], 0)
        np.testing.assert_array_equal(w[7:, :, 0], 60 / 64)
        np.testing.assert_array_equal(w[4:7, 4:, 0], 1)
        h[2, 1, 2] = 7
        with self.assertRaises(ValueError):
            allocate(h, flag)
