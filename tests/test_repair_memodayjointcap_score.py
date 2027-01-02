import itertools
import unittest

import numpy as np
from rtm_repair_memodayjointcap_score import bound, tabulate


class Joint(unittest.TestCase):
    def test_dual(self):
        rng = np.random.default_rng(9608)
        values = rng.integers(-15, 16, size=(5, 3, 6))
        for count in (5, 6):
            num, w = bound(values, count, 64)
            self.assertEqual(num, (values @ w).max(-1).sum())
            exact = max(
                values[range(5), a, :count].sum(0).min()
                for a in itertools.product(range(3), repeat=5)
            )
            self.assertGreaterEqual(num, exact * w.sum())
            self.assertFalse(w[count:].any())

    def test_off_not_always_equal(self):
        scores = np.ones((8, 3, 16, 16))
        scores[3, 1] = -1
        ticks = np.zeros((1, 2, 2, 32), np.uint8)
        labels = np.ones((16, 16, 2), bool)
        truth = np.ones((1, 2, 32))
        net = tabulate({"pred": scores, "boost": scores}, truth, ticks, labels)
        np.testing.assert_array_equal(net[..., 0, 0], 4)
        np.testing.assert_array_equal(net[..., 1:, :], 0)
        np.testing.assert_array_equal(net[..., 0, 1:], 0)
        ticks[0, 1, 1, 1] = 1
        with self.assertRaises(ValueError):
            tabulate({"pred": scores, "boost": scores}, truth, ticks, labels)
