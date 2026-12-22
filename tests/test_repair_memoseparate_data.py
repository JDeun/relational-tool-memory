import unittest

import numpy as np
import rtm_repair_memoseparate_data as p


class Merge(unittest.TestCase):
    def test_check_pairs(self):
        a = {
            "trainText": np.array(["a", "b"]),
            "trainKey": np.array([1, -1]),
            "trainTrust": np.zeros((4, 2, 2)),
            "trainMass": np.array([[[1, 2], [2, 1]]]),
            "profiles": p.TRUST,
            "general": np.array(["hi"]),
        }
        b = {**a, "testText": np.array(["c", "d"])}
        del b["trainText"]
        d = p.combine(b, a)
        np.testing.assert_array_equal(d["trainText"], a["trainText"])
        with self.assertRaises(ValueError):
            p.combine({**b, "testText": np.array(["b"])}, a)
        with self.assertRaises(AssertionError):
            p.combine({**b, "trainKey": np.array([2, -2])}, a)
        a["trainMass"][0, 0] = 2
        with self.assertRaises(AssertionError):
            p.combine(b, a)
