import unittest

import numpy as np
from rtm_repair_memotimed_verify import effects, gains


class Replay(unittest.TestCase):
    def test_best(self):
        y = np.array([[9, 4, 5, 6, 8, 3], [6, 6, 2, 3, 0, 1]])
        np.testing.assert_array_equal(gains(y), [[6, 1], [5, 0]])

    def test_lag(self):
        y = np.ones((2, 128, 24, 6), int)
        req = np.full_like(y, -1)
        req[1, 4, [3, 23], 0] = 1
        a = effects(
            {"review": req, "pre": 1 - y, "shadow": 1 - y[..., 0]}, y[..., 0], y
        )
        np.testing.assert_array_equal(a[1, 1], [[2, 0, 2, 2, 0], [1, 0, 1, 1, 0]])
