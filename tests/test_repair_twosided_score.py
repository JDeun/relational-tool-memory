import unittest

import numpy as np
import rtm_repair_twosided_score as s


class Bounds(unittest.TestCase):
    def test_contested(self):
        values = np.zeros((1, 1, 5, 82), dtype=int)
        values[0, 0, 1, 0::2] = 2
        values[0, 0, 2, 1::2] = 2
        weight = np.array([[0.5]])
        count = np.zeros((1, 1, 5), int)
        count[..., 1:3] = 2048
        mix = np.ones(82, int)
        mix[:2] += 2048
        r = s.bounds(s.certificate(values, weight, count, mix))
        self.assertAlmostEqual(r["lower"], 0.5)
        self.assertAlmostEqual(r["upper"], 0.5)
        self.assertTrue(r["tight"])
        with self.assertRaises(ValueError):
            s.certificate(values, weight, count, mix * 0)

    def test_bad(self):
        with self.assertRaises(ValueError):
            s.bounds(np.tile([1.0, 0.0, 0.0], (82, 1)))
