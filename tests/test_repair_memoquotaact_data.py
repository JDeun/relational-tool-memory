import unittest

import numpy as np
from rtm_repair_memoquotaact_data import public, report, schedule


class Data(unittest.TestCase):
    def test_training_cycles(self):
        i, t = schedule()
        for a in (0, 1):
            for cycle in i[t == a].reshape(4, 64):
                np.testing.assert_array_equal(np.sort(cycle), np.arange(64))

    def test_split(self):
        d = report()[1]
        view = public(d)
        for key in ("now", "mode", "old", "target", "weight", "allowed"):
            self.assertNotIn(key, view)
        for key in ("target", "weight", "allowed", "mode", "old"):
            d[key][64:] = 0
        for k, v in public(d).items():
            np.testing.assert_array_equal(v, view[k])
        np.testing.assert_array_equal(view["keys"][2::4], view["keys"][3::4])
        self.assertEqual(view["mass"].sum(), 1)
        self.assertEqual(view["train"].shape, (64, 2))
