import unittest

import numpy as np
import rtm_repair_recommit_policy as r


class Plan(unittest.TestCase):
    def test_edit(self):
        rng = np.random.default_rng(7276)
        s = rng.integers(4, size=r.p.prev.PATH)
        x = np.zeros((*s.shape, 6), np.int8)
        x[..., 3] = 5 + s
        a = r.plan(s, x)
        np.testing.assert_array_equal(
            a["options"],
            [[0, 1, 5, 9, 11], [0, 2, 6, 10, 12], [0, 3, 7, 10, 11], [0, 4, 8, 9, 12]],
        )
        y = a["stages"]
        np.testing.assert_array_equal(y[..., 0] + y[..., 4], 5 + s)
        for j in range(4):
            np.testing.assert_array_equal(y[:, j, ..., 0] == 0, s[:, j] == j)
        with self.assertRaises(ValueError):
            r.plan(s, x * 0)
