import unittest

import numpy as np
import rtm_repair_memolearn_data as m


class Split(unittest.TestCase):
    def test_groups(self):
        _, d = m.report()
        self.assertEqual(d["trainPhi"].shape, d["testPhi"].shape)
        self.assertFalse(set(d["train"][..., 0].flat) & set(d["runs"][..., 0].flat))
        with self.assertRaises(ValueError):
            m.split(d, d)
        with self.assertRaises(ValueError):
            m.split(d, {**d, "operators": np.array(["other"])})

    def test_single_record(self):
        runs = np.tile(np.array([["(7,)", "5", "9"]]), (32, 3, 1))
        a = m.encode(runs)
        runs[-1, -1, 2] = "8"
        b = m.encode(runs)
        np.testing.assert_array_equal(a[:-1], b[:-1])
        np.testing.assert_array_equal(a[-1, -1, 0], b[-1, -1, 0])
        self.assertFalse(np.array_equal(a[-1, -1, 1], b[-1, -1, 1]))
