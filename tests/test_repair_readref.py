import unittest

import numpy as np
import rtm_repair_readref_policy as src


class Reference(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((3, 1024, 3))
        self.y = src.read.targets(np.arange(64) % 2)
        self.x[:] = np.repeat(np.arange(64) % 2 * 6 - 3, 16)[:, None]
        self.x[:, :, 2] = self.y[:, 2]
        self.x[0, :, :2] += self.y[:, :2]
        self.m = np.array([[0.8, -5 / 6], [0.59, 0.1]])

    def test_shifted_signal_and_controls(self):
        bits, score = src.policies(self.x, self.m)
        for i in (0, 3, 5, 6, 7, 8):
            np.testing.assert_array_equal(bits[i], self.y[:, :2])
            np.testing.assert_array_equal(score[i], score[0])
        np.testing.assert_array_equal(bits[1], 0)
        np.testing.assert_array_equal(bits[2], self.y[:, :2] * [1, -1])
        self.assertAlmostEqual((bits[4] == self.y[:, :2]).mean(), 0.5)

    def test_leaky_reference(self):
        for row in (1, 2):
            bad = self.x.copy()
            bad[row, 1, 1] = 0
            with self.assertRaises(ValueError):
                src.policies(bad, self.m)

    def test_swapping_order_cancels_constant_route(self):
        self.x[:, :, 2] = 0
        _, baseline = src.policies(self.x, self.m)
        self.x[:, :, 2] = 1
        _, biased = src.policies(self.x, self.m)
        np.testing.assert_array_equal(baseline[6:], biased[6:])
        self.assertFalse(np.array_equal(baseline[0], biased[0]))
