import unittest

import numpy as np
import rtm_repair_memoseparateeffect_policy as p


class TestMask(unittest.TestCase):
    def test_mask(self):
        fresh = np.zeros((64, 2, 2), np.int64)
        fresh[:, 0, 1] = 1
        fresh[32:, 1, 1] = 1
        rows = np.zeros((64, 3, 3), np.int64)
        rows[:, :2, 1:] = fresh

        def run():
            return p.policy({"runs": rows.astype(str)}, {"returns": fresh})["eligible"]

        flag = run()
        np.testing.assert_array_equal(flag[0], [[True, False], [False, True]])
        self.assertTrue(flag[32:].all())
        fresh[1, 0, 1] = 0
        with self.assertRaises(AssertionError):
            run()
        rows[1, 0, 2] = 0
        with self.assertRaises(ValueError):
            run()
