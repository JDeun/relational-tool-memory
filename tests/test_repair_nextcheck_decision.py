"""Paired comparisons include all paths, both readers and both required controls."""

import unittest

import numpy as np
import rtm_repair_nextcheck_decision as gate
from rtm_repair_nextcheck_paths import bootstrap, metrics


class NextCheckScreen(unittest.TestCase):
    def test_frozen_thresholds(self):
        center = np.zeros((3, 10))
        center[:, :5] = [0.001, 0.001, -0.001, -0.001, 0.001]
        band = np.stack([center - 0.0001, center + 0.0001])
        center[2, :] = -1
        self.assertTrue(gate.decide(center, band).all())
        for row in (0, 1):
            for i in range(7):
                c, b = center.copy(), band.copy()
                if i in (2, 3):
                    b[0, row, i - 2] = 0
                elif i == 6:
                    c[row, 4] += 0.00001
                else:
                    c[row, i if i < 2 else i - 2] -= 0.00001
                expected = np.ones((2, 7), bool)
                expected[row, i] = False
                np.testing.assert_array_equal(gate.decide(c, b), expected)
        band[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            gate.decide(center, band)

    def test_equal_conditions_and_strata(self):
        x = {
            "reward": np.zeros((2, 8, 4, 2, 32)),
            "brier": np.zeros((8, 4, 2, 32)),
            "switch": np.zeros((8, 2, 2, 32, 4)),
        }
        x["reward"][1, 7] = np.array([0.25, 0.125, 0.5, 0.875])[:, None, None]
        x["switch"][3, 1, ..., 1] = 7
        m = metrics(x)
        np.testing.assert_array_equal(m[7, :4, 1, 1], [0, 0.5, 0, 0.25])
        np.testing.assert_array_equal(m[3, 9], 7)
        # All four strata constant, so every resample should have identical means.
        x["brier"][:, :, :, 1::2] = 0.25
        x["brier"][:, :, 1, :] += 0.5
        m = metrics(x)[[0, 3, 7]]
        band = bootstrap(m)
        np.testing.assert_allclose(band, np.stack([m.mean((2, 3))] * 2))
        self.assertEqual(band[0, 0, 4], 0.375)
        m[0, 0, 0, 0] = 1
        m[1, 1] = m[0, 0] * 2
        band = bootstrap(m)
        self.assertGreater(band[1, 0, 0], band[0, 0, 0])
        np.testing.assert_array_equal(band[:, 0, 0] * 2, band[:, 1, 1])
