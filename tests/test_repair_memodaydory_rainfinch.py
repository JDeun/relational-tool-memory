import unittest

import numpy as np
import rtm_repair_memodaydory_rainfinch as t


class Stationary(unittest.TestCase):
    def test_same(self):
        def case(k):
            return t.sample(np.random.default_rng(957341), (0, k), 32)[0]

        for a, b in zip(case(0), case(3), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_choice(self):
        k = np.array([0, 1, 2, 3])
        p = np.zeros((4, len(t.NAMES), 4))
        p[:, :, 0] = 1
        p[2, 3] = [0, 1, 0, 0]
        c = t.select(p, np.array([0, 0, 1, 0]), k)
        np.testing.assert_array_equal(c["cautious"], [0, 0, 3, 0])
