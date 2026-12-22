import unittest

import numpy as np
import rtm_repair_memomasknumshift_policy as p


class Policy(unittest.TestCase):
    def test_abstain(self):
        i = np.array([4, 0, 6, 6])
        j = np.array([4, 4, 2, 2])
        q = (np.array([3, 4, 3, 2]) + 1) / 14
        take, w = p.allocated(i, j, q, [1, 4])
        np.testing.assert_array_equal(take, [1, 0, 0, 1])
        np.testing.assert_array_equal(w, [0.5, 0, 1, 1])
        with self.assertRaises(ValueError):
            p.allocated(i, j, q, [4, 1])

    def test_cost(self):
        i, j, k = np.indices((13, 13, 13)).reshape(3, -1)
        for cost in ([1, 1], [1, 5], [2, 7], [3, 4]):
            take, w = p.allocated(i, j, (k + 1) / 14, cost)
            table = p.parent.schedule(cost)
            np.testing.assert_array_equal(take * w, table[:, 1, 1])
            np.testing.assert_array_equal(~take, table[:, 0, 0])
