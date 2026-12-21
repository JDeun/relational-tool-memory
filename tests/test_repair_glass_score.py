import unittest

import numpy as np
import rtm_repair_glass_score as s


class DecisionGates(unittest.TestCase):
    def setUp(self):
        self.pair = np.arange(128).reshape(64, 2) % 8
        self.rates = np.full((1, 1, 2, 15, 64), 0.55)
        self.rates[:, :, :, 0] = 0.57
        self.bits = np.full((*self.rates.shape, 2), 0.9)
        self.bits[:, :, 1, 0] = 0.93

    def gate(self):
        return s.screen(
            {"rate": self.rates, "bitRate": self.bits}, self.pair, np.ones(2, bool)
        )

    def test_no_claim_from_bits_alone(self):
        self.assertTrue(self.gate()["transport"])
        self.rates[:, :, 0, 1] = 0.58
        self.assertFalse(self.gate()["transport"])
        np.testing.assert_array_equal(self.gate()["unique"], [False, True])

    def test_controls(self):
        self.rates[:, :, :, [7, 8]] = 0.7
        self.assertTrue(self.gate()["unique"].all())
        self.rates[:, :, 1, 11] = 0.61
        np.testing.assert_array_equal(self.gate()["unique"], [True, False])
        self.bits[:, :, 1, 0] = 0.929
        self.assertFalse(self.gate()["transport"])

    def test_removal(self):
        self.rates[:, :, :, 0] = 0.55
        self.rates[:, :, :, 0, ::4] = 0.65
        self.assertFalse(self.gate()["unique"].any())
