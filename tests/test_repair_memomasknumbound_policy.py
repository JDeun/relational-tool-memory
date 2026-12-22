import unittest

import numpy as np
import rtm_repair_memomasknumbound_policy as p


class Matched(unittest.TestCase):
    def test_pairs(self):
        v = np.zeros((2, 64, 2, 2, 2, 19))
        v[..., [0, 8, 9]] = 1
        v[..., [1, 4]] = -1
        g = p.policy({"vote": v})["gap"]
        np.testing.assert_array_equal(g[0, 0, 0, 0, 0], [[2, 1], [-2, -2]])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            p.policy({"vote": np.zeros(1)})
