import unittest

import numpy as np
import rtm_repair_transferpanel_score as study


class HeldOutTests(unittest.TestCase):
    def setUp(self):
        self.pair = np.arange(128).reshape(64, 2) % 8
        self.r = np.full((1, 1, 2, 16, 64), 0.55)
        self.r[0, 0, 1, 15] = 0.553
        self.b = np.full((*self.r.shape, 2), 0.9)
        self.b[0, 0, 1, 15] = 0.91
        self.passed = np.ones(2, bool)

    def gate(self):
        return study.screen({"rate": self.r, "bitRate": self.b}, self.pair, self.passed)

    def test_improved_does_not_imply_unique(self):
        self.assertTrue(self.gate()["transfer"])
        self.assertFalse(self.gate()["unique"].any())
        self.b[0, 0, 1, 15] = 0.909
        self.assertFalse(self.gate()["transfer"])

    def test_leave_out_matters(self):
        self.r[0, 0, 1, 15] = 0.5499
        self.r[0, 0, 1, 15, ::4] = 0.57
        self.assertGreater(self.gate()["delta"][1], 0.003)
        self.assertFalse(self.gate()["transfer"])

    def test_diagnostics_and_rollback(self):
        self.r[0, 0, :, 15] = 0.58
        self.r[0, 0, :, [7, 8]] = 0.6
        self.assertTrue(self.gate()["unique"].all())
        self.r[0, 0, 0, 11] = 0.6
        np.testing.assert_array_equal(self.gate()["unique"], [False, True])
        self.passed[1] = False
        self.assertFalse(self.gate()["unique"].any())
        self.assertFalse(self.gate()["transfer"])
