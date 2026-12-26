import unittest

import numpy as np
import rtm_repair_match_verify as v


class Matched(unittest.TestCase):
    def test_split(self):
        c = np.zeros((5, 9))
        c[0, 0], c[0, 4], c[3, 0], c[3, 4] = 0.12, 0.14, 0.11, 0.15
        np.testing.assert_allclose(v.detail.split(c, 4), [0.03, 0, 0.03], atol=1e-15)
        c[3, 0] = 0.13
        np.testing.assert_allclose(v.detail.split(c, 4), [0.02, 0.01, 0.03], atol=1e-15)

    def test_paid_diff(self):
        buy = np.zeros((1, 1, 5, 3, 4), bool)
        choice = np.zeros((1, 1, 9, 3, 4), bool)
        choice[:, :, 4, 1, 2] = True
        buy[:, :, :, 1, 2] = True
        buy[:, :, 1, 1, 2] = False
        np.testing.assert_array_equal(v.mismatches(buy, choice)[2], [1, 0, 1, 0, 0, 0])

    def test_ratios(self):
        avg = np.zeros((5, 9, 3))
        avg[:] = [0.15, 0.75, 0.075]
        d = v.detail.compare(avg)
        np.testing.assert_allclose(d["unaided"], 0.7)
        np.testing.assert_allclose(d["cost"], 0.18)
        avg[1, 0, 1] = 1.0
        with self.assertRaises(ValueError):
            v.detail.compare(avg)
