import unittest

import numpy as np
import rtm_repair_memowhichside_policy as p


class TestCheck(unittest.TestCase):
    def test_rank(self):
        m = np.zeros((4, 2, 8))
        m[:, 0, 0] = 3
        m[:, 1, 0] = 1
        m[:, :, 1] = 1
        m[:, 1, 1] = -1
        self.assertEqual(p.rank(m, np.sign(m))[0, 0].tolist(), [0, 1, -1, -1])
        np.testing.assert_array_equal(p.rank(m, np.sign(m))[:, 2:], 0)
        order = p.rank(m, np.sign(m))
        m[1:] *= -2
        np.testing.assert_array_equal(p.rank(m, np.sign(m))[0], order[0])

    def test_mismatch(self):
        with self.assertRaises(AssertionError):
            p.rank(np.ones((2, 8)), np.zeros((2, 8)))
