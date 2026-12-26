import unittest

import numpy as np
import rtm_repair_memomasknumskip_policy as p


class Policy(unittest.TestCase):
    def test_cases(self):
        table = p.schedule([1, 3]).reshape(13, 13, 13, 3, 2)
        self.assertEqual(table[9, 1, 6, 0, 0], 1)
        self.assertEqual(table[9, 1, 0, 1, 1], 1)
        self.assertEqual(table[1, 9, 1, 2, 0], 1)
        self.assertEqual(table[3, 3, 0, 2, 0], 0.5)
        self.assertEqual(table[3, 3, 3, 0, 0], 1)
        np.testing.assert_array_equal(table.sum((-1, -2)), 1)

    def test_last(self):
        v = np.zeros((2, 64, 2, 2, 2, 17))
        v[:, :, :, :, 0, 5] = 1
        v[:, :, :, :, 1, 5] = -1
        np.testing.assert_array_equal(p.estimate(v), [0, 1])
        with self.assertRaises(ValueError):
            p.estimate(v[:1])

    def test_no_benefit(self):
        np.testing.assert_array_equal(p.schedule([0, 0])[:, 0, 0], 1)
