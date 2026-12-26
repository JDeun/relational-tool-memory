import unittest

import numpy as np
import rtm_repair_apicheck_policy as p


class Allocation(unittest.TestCase):
    def test_balance(self):
        d = p.assign()
        x = d["event"] * 4 + d["display"] * 2 + d["key"]
        np.testing.assert_array_equal(np.sort(x.ravel()), np.arange(512))
        for r in x:
            np.testing.assert_array_equal(np.bincount(r % 16), [2] * 16)

    def test_stable(self):
        d = p.assign()
        lo = p.choose(np.zeros((2, 16, 32)), d["tie"])
        np.testing.assert_array_equal(lo[0], d["tie"] < 8)
        self.assertTrue((lo.sum(-1) == 8).all())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            p.choose(np.ones((16, 32)), np.zeros((16, 32), int))

    def test_zero(self):
        a, b = p.bind(
            {"logits": np.zeros((25, 320, 2))}, np.zeros((128, 2, 2, 6)), p.assign()
        )
        self.assertFalse(a.any() or b.any())
