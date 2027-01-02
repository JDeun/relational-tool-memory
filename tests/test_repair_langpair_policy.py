import unittest

import numpy as np
import rtm_repair_langpair_policy as p


class FourPanels(unittest.TestCase):
    def test_ordinary_is_shared(self):
        x = {"ordinaryError": np.arange(6), "sharedLogits": np.arange(12).reshape(3, 4)}
        for k in range(3):
            y = p.select(x, k)
            np.testing.assert_array_equal(y["ordinaryError"], x["ordinaryError"])
            np.testing.assert_array_equal(y["sharedLogits"], x["sharedLogits"][k])
        with self.assertRaises(ValueError):
            p.select(x, -1)
        with self.assertRaises(ValueError):
            p.select({**x, "bad": np.empty((2, 3))}, 0)

    def test_missing(self):
        data = [{"choice": np.array(j)} for j in range(4)]
        np.testing.assert_array_equal(p.stack(data)["choice"], np.arange(4))
        with self.assertRaises(ValueError):
            p.stack(data[1:])
        with self.assertRaises(ValueError):
            p.stack([*data[:3], {"other": None}])
