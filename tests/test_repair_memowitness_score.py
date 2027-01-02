import unittest

import numpy as np
from rtm_repair_memowitness_score import compare, selection


class Stats(unittest.TestCase):
    def test_collision(self):
        runs = np.zeros((64, 3, 3), int)
        w = np.zeros((64, 2, 2, 2, 2), int)
        np.testing.assert_array_equal(selection(runs, w), 0)
        runs[:, 0, 1] = 1
        a = selection(runs, w)
        self.assertGreater(a[0, 0], 0)
        np.testing.assert_allclose(a[0], a[2], rtol=0, atol=1e-12)
        np.testing.assert_allclose(a[0, 1:], a[0, 1], atol=1e-12)
        runs[:, 1, 2] = 1
        np.testing.assert_allclose(selection(runs, w), a * 2, atol=1e-12)

    def test_guard(self):
        g = np.full((2, 16, 4, 13), 0.5)
        g[..., 0] = 0.8
        g[0, :, 3, 0] = 0.45
        y = compare({"groups": g, "changed": np.ones_like(g)}, 4, 7, 4)
        np.testing.assert_array_equal(y["internal"], [False, True])
