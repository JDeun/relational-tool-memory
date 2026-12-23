import unittest

import numpy as np
from rtm_repair_memodayceiling4_score import summarize


class Finite(unittest.TestCase):
    def setUp(self):
        target = np.zeros((64, 4), dtype=int)
        self.truth = {
            "target": target,
            "truth": np.stack((target, np.tile([0, 1, 1, 0], (64, 1))), axis=2),
        }
        self.p = np.ones((2, 7, 64, 4), dtype=int)
        self.i = np.ones((2, 4, 64, 4), dtype=int)

    def score(self):
        return summarize({"pred": self.p, "intervention": self.i}, self.truth)

    def test_overlapping_success(self):
        self.p[:, 3, :, 0] = 0
        self.p[:, 4, :, 1] = 0
        self.p[:, 5, :, 2] = 0
        self.i[:, 0] = self.p[:, 3]
        self.i[:, 1, :, 1:] = 0
        outcome = self.score()
        np.testing.assert_array_equal(outcome["policyCap"], [[64, 192]] * 2)
        np.testing.assert_array_equal(outcome["requestCap"], [[192, 256]] * 2)
        np.testing.assert_array_equal(outcome["sensitivity"], 128)

    def test_rescue_and_exact_cutoff(self):
        self.p[:, 1] = 0
        self.p[0, 1, :2] = 1
        self.p[0, 1, 1, :2] = 0
        self.p[0, 5] = 0
        result = self.score()
        np.testing.assert_array_equal(result["rescued"], [0, 256])
        np.testing.assert_array_equal(result["room"], [[True, True], [False, False]])
        self.i[0, 0, 0, 0] = 0
        with self.assertRaises(AssertionError):
            self.score()
