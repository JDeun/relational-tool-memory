import unittest

import numpy as np
import rtm_repair_memotransferaccept_policy as p


class Accept(unittest.TestCase):
    def test_wrong(self):
        pred = np.array([[1.0, -1.0], [-1.0, 1.0]])
        np.testing.assert_array_equal(p.decide(pred, 0), [True, False])
        np.testing.assert_array_equal(p.decide(pred, 6), False)
        np.testing.assert_array_equal(p.decide(pred, 12), [False, True])

    def test_two_tickets(self):
        w = np.zeros((3, 2, 2, 14))
        w[0, 0, :, 0] = 1
        w[2, 1, :, 0] = 1
        c = np.ones((2, 169, 64, 2, 2, 2, 6), np.int8)
        c[..., 4] = 0
        i, j = np.indices((13, 13)).reshape(2, -1)
        a = p.allocate(
            c,
            np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1)),
            np.zeros((3, 3, 64, 2, 2, 2, 3)),
            w,
        )
        np.testing.assert_array_equal(
            a[0, 13, 0, 0, 0, 0, 0],
            [[1, 0], [1, 1], [0, 0], [1, 0], [0, 1], [0, 2], [0, 0]],
        )
        np.testing.assert_array_equal(a[1, ..., 0, :], 0)
        self.assertLessEqual(a.sum(-1).max(), 2)
