import unittest

import numpy as np
import rtm_repair_memodaydory_tealpetrel as t


class Pruning(unittest.TestCase):
    def test_boundary(self):
        actions = {"direct": np.ones(4), "fact": np.array([1, 0, 0, 0])}
        q = np.array([[0, 0], [0, 0.08], [0.08, 0], [0.2, 0.1]])
        np.testing.assert_array_equal(t.narrow(actions, q), [False, True, True, False])

    def test_posteriors(self):
        j = np.ones((3, 2, 2, 4)) / 8
        j[1, :, 1, 1] = 0.3
        l = np.zeros((3, 4, 4))
        l[:, :, 0] = 1
        flags, *_ = t.invariance(j, l, np.zeros(3, int))
        np.testing.assert_array_equal(flags[0], [True] * 3)
        np.testing.assert_array_equal(flags[-1], [True, False, True])
