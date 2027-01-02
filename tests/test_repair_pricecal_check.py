"""Synthetic checks of the trusted-pair inference and padded support."""

import unittest
from fractions import Fraction

import numpy as np
from rtm_repair_pricecal_check import calibrate


class PriceCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mass, cls.estimate = calibrate()

    def test_layout_and_support(self):
        self.assertEqual(self.mass.shape, (6, 5, 17))
        self.assertEqual(self.estimate.shape, (6, 17))
        self.assertEqual(self.mass.dtype, np.float64)
        self.assertEqual(self.estimate.dtype, np.float64)
        np.testing.assert_allclose(self.mass.sum(axis=2), 1, rtol=0, atol=3e-16)
        for i, n in enumerate((0, 1, 2, 4, 8, 16)):
            np.testing.assert_array_equal(self.mass[i, :, n + 1 :], 0)
            np.testing.assert_array_equal(self.estimate[i, n + 1 :], 0)
            self.assertTrue(np.all(np.diff(self.estimate[i, : n + 1]) < 0))

    def test_empty_single_and_persistent_cases(self):
        np.testing.assert_array_equal(self.mass[0, :, 0], 1)
        self.assertEqual(self.estimate[0, 0], 0.5)
        np.testing.assert_array_equal(self.mass[1, :, 1], [0.32, 0.24, 0.16, 0.08, 0])
        np.testing.assert_array_equal(self.estimate[1, :2], [23 / 42, 0.25])
        np.testing.assert_array_equal(self.mass[:, 4, 0], 1)
        np.testing.assert_array_equal(self.mass[:, 4, 1:], 0)

    def test_repeated_trials_and_posterior(self):
        error = Fraction(1, 5)
        grid = [Fraction(j, 4) for j in range(5)]
        for i, n in enumerate((0, 1, 2, 4, 8, 16)):
            probabilities = []
            for j, c in enumerate(grid):
                disagreement = (1 - c) * 2 * error * (1 - error)
                counts = [Fraction(1)]
                for _ in range(n):
                    updated = [Fraction(0)] * (len(counts) + 1)
                    for k, weight in enumerate(counts):
                        updated[k] += weight * (1 - disagreement)
                        updated[k + 1] += weight * disagreement
                    counts = updated
                probabilities.append(counts)
                np.testing.assert_array_equal(
                    self.mass[i, j, : n + 1], list(map(float, counts))
                )
            for k, likelihood in enumerate(zip(*probabilities, strict=True)):
                posterior = [p / sum(likelihood) for p in likelihood]
                mean = sum(c * p for c, p in zip(grid, posterior, strict=True))
                self.assertEqual(self.estimate[i, k], float(mean))
