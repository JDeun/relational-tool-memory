"""Preserve matched reader and probe controls and full path denominators."""

import unittest

import numpy as np
from rtm_repair_switchboard_decision import decide
from rtm_repair_switchboard_paths import average, contrasts, masks


class SwitchboardGates(unittest.TestCase):
    def test_controls(self):
        level = np.zeros((3, 4, 5, 6, 12))
        level[2, 3, 1:3] = 0.8
        level[1, 3, 1] = 0.6
        level[0, 3, 2] = 0.4
        level[2, 1] = 0.5
        level[2, 2, 1:3] = 0.75
        level[2, 3, 0] = 0.2
        level[2, 3, 3] = 0.1
        level[2, 3, 4] = 0.25
        actual = contrasts(level)
        wanted = np.array([0.6, 0.5, 0.3, 0.8, 0.05, -0.3, -0.4, -0.25])[:, None, None]
        np.testing.assert_allclose(actual, np.broadcast_to(wanted, actual.shape))

    def test_timing(self):
        w = {"onset": np.array([[5, 10]]), "end": np.array([[30, 43]])}
        early, after = masks(w)
        x = np.broadcast_to(np.arange(96)[None, None, :, None], (1, 2, 96, 2))
        np.testing.assert_array_equal(average(x, early), [[17, 26]])
        np.testing.assert_array_equal(average(x, after), [[37.5, 50.5]])

    def test_strict_lower_bound(self):
        center = np.r_[np.full(4, 0.01), np.full(4, -0.01)]
        band = np.stack([center - 0.001, center + 0.001])
        self.assertTrue(decide(center, band)["general"])
        band[0, 1] = 0
        self.assertFalse(decide(center, band)["intervention"])
        self.assertTrue(decide(center, band)["relation"])
        center[4] = -0.011
        self.assertFalse(decide(center, band)["relation"])
        with self.assertRaises(ValueError):
            decide(center, band[::-1])
