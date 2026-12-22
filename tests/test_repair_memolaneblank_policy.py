import unittest

import numpy as np
from rtm_repair_memolaneblank_policy import compare


class Align(unittest.TestCase):
    def test_new_example(self):
        a = np.ones((32, 2, 2, 5), int)
        old = {
            "position": np.ones((32, 2), int),
            "symbols": np.arange(3),
            "block": np.array(2),
            "tokens": a,
            "movement": np.ones((32, 2)),
        }
        b = np.ones((32, 2, 2, 7), int)
        b[:, :, :, 3:] = 5
        compare(old, {**old, "tokens": b})
        b[0, 0, 1, 2] = 9
        with self.assertRaises(AssertionError):
            compare(old, {**old, "tokens": b})
