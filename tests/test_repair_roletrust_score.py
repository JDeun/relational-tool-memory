import unittest

import numpy as np
import rtm_repair_roletrust_score as score


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.rate = np.full((13, 3, 2, 21, 64), 0.6)
        self.brier = np.full_like(self.rate, 0.25)
        self.rate[:, 0, :, 7] = 0.62
        self.brier[:, :, :, 7] = 0.23
        self.pair = np.arange(128).reshape(64, 2) % 8
        self.passed = np.ones(2, bool)

    def result(self):
        return score.screen(self.rate, self.brier, self.pair, self.passed)

    def test_thresholds(self):
        self.assertTrue(self.result()["improved"].all())
        self.assertTrue(self.result()["weakening"].all())
        self.rate[:, 2, 1, 7] = 0.625
        self.assertFalse(self.result()["weakening"][1])
        self.brier[:, :, 1, 7] = 0.23001
        np.testing.assert_array_equal(self.result()["improved"], [True, False])
        self.rate[0, 0, 0, 7] = 0.594
        self.assertFalse(self.result()["improved"].any())

    def test_direct_and_replay(self):
        self.rate[:, :, :, 14] = 0.99
        self.assertTrue(self.result()["unique"].all())
        for i in score.policy.DIRECT:
            self.rate[:, :, 0, i] = 0.611
            np.testing.assert_array_equal(self.result()["unique"], [False, True])
            self.rate[:, :, 0, i] = 0.6
        self.passed[1] = False
        self.assertFalse(self.result()["unique"][1])

    def test_leave(self):
        self.rate[:, 0, :, 7] = 0.6
        self.rate[:, 0, :, 7, ::4] = 0.68
        self.assertTrue(self.result()["improved"].all())
        self.assertFalse(self.result()["unique"].any())
