import unittest

import numpy as np
import rtm_repair_memodaydory_currentgull as q


class Reversed(unittest.TestCase):
    def test_roundtrip(self):
        p = np.arange(5 * 51).reshape(5, 51)
        np.testing.assert_array_equal(q.transpose(q.transpose(p)), p)

    def test_registry(self):
        t = np.random.default_rng(81399001).uniform(0.01, 0.9, size=(5, 9, 9, 22))
        p = q.e.Plan(
            np.zeros(5, int),
            np.array([[2, 2, 2], [3, 3, 4], [4, 5, 4], [6, 7, 7], [2, 3, 4]]),
        )
        buf = q.pack(t, p)
        self.assertEqual(len(buf[1]), 10)
        for y in range(3):
            actual = q.seal(buf, np.full(5, y - 1))
            np.testing.assert_array_equal(
                actual[:, 25:], q.r.block(t, p.first, p.branches[:, y])
            )
