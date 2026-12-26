import unittest

import numpy as np
from rtm_repair_memolaneexample_policy import check_edit


class Changed(unittest.TestCase):
    def test_isolated_edit(self):
        a = np.ones((32, 2, 2, 5), int)
        old = {
            "position": np.ones((32, 2), int),
            "symbols": np.arange(3),
            "block": np.array(2),
            "tokens": a,
        }
        b = a.copy()
        b[:, :, :, 3] = 4
        np.testing.assert_array_equal(check_edit(old, {**old, "tokens": b}), 3)
        b[0, 0, 1, 1] = 7
        with self.assertRaises(AssertionError):
            check_edit(old, {**old, "tokens": b})
        b = a.copy()
        b[:, :, :, 0] = 4
        with self.assertRaises(ValueError):
            check_edit(old, {**old, "tokens": b})
