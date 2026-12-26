import unittest

import numpy as np
from rtm_repair_memodayoffset_score import decisions, training


class DigitTest(unittest.TestCase):
    def test_full_fit(self):
        offers = np.tile([6, 2], (2, 16, 1))
        scores = np.zeros((2, 5, 16, 8))
        scores[:, 1, :, 6] = 1
        scores[:, [3, 4], :, 6] = 3
        shifts = np.zeros((3, 8))
        shifts[2, 6] = 3
        scores[:, 3, :, 6] += 1
        np.testing.assert_array_equal(training(offers, scores, shifts), [0, 32, 32])

    def test_transfer_and_adoption(self):
        x = np.zeros((4, 2, 9), dtype=int)
        s = {"joint": x[:, :, :8].copy(), "hits": x, "passed": np.ones((4, 2), bool)}
        s["passed"][0, 0] = False
        s["joint"][3, :, 1] = [12, 13]
        np.testing.assert_array_equal(decisions(s)["transfer"], [False, True])
        np.testing.assert_array_equal(decisions(s)["adopt"], [False, True])
        x[3, 1, 4] = 1
        self.assertFalse(decisions(s)["transfer"].any())
