import unittest

import numpy as np
import rtm_repair_memocalcvalue_score as s


class Pair(unittest.TestCase):
    def test_one_exact(self):
        v = np.zeros((2, 64, 2, 2, 10), np.int8)
        v[:, :, :, 1] = np.array([1, -1])[:, None]
        o = np.zeros((2, 64, 2, 2, 10, 5), np.int8)
        g = s.evaluate({"vote": v, "order": o})["overall"]
        np.testing.assert_array_equal(g[0, 0, 0], [0.75, 0.5])
        np.testing.assert_array_equal(g[0, 0, 5], [0.5, 0.25])
        np.testing.assert_array_equal(g[0, 0, 6], [1, 1])

    def test_no_move(self):
        v = np.zeros((2, 64, 2, 2, 10), np.int8)
        o = np.ones((2, 64, 2, 2, 10, 5), np.int8)
        y = s.evaluate({"vote": v, "order": o})
        np.testing.assert_array_equal(y["gain"], 0)
        np.testing.assert_array_equal(y["keep"], False)
