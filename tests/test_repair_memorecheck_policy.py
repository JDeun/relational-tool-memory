import unittest

import numpy as np
import rtm_repair_memorecheck_policy as p


class Recheck(unittest.TestCase):
    def test_no_query(self):
        a = np.array(
            [[["(3,)", "3", "-3"], ["(7,)", "7", "-7"], ["not an argument", "x", "y"]]]
            * 32
        )
        with self.assertRaises(ValueError):
            p.priority(a)
        m = p.priority(a[:, :2])
        self.assertTrue(np.all(m[:, 0, 0] > m[:, 0, 1]))
        np.testing.assert_array_equal(p.priority(a[:, :2, [0, 2, 1]]), m[:, ::-1, ::-1])

    def test_swap(self):
        votes = np.zeros((2, 32, 2, 2, 17), np.int8)
        votes[:, :, :, 0, [10, 11, 16]] = 1
        votes[:, :, :, 1, [4, 1, 15]] = -1
        votes[:, :, :, 1, [7, 9, 14]] = 1
        r, k = p.dispatch(votes)
        self.assertTrue((r[:, :, :, 1, 0] == 1).all())
        self.assertTrue((r[:, :, :, 1, 1] == -1).all())
        self.assertFalse(r[:, :, :, 0].any())
        self.assertTrue((k[:, :, :, 1] == 1).all())
