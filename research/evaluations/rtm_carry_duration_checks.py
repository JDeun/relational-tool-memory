"""Calibration bounds and causal re-entry logic."""

import unittest
from itertools import combinations_with_replacement

import numpy as np
import rtm_carry_duration as trial


class CalibrationChecks(unittest.TestCase):
    def test_known_average_and_ties(self):
        a = np.array([1.0, 1.0, 0.0, 2.0, 1.0])
        beta = np.array([1.0, 0.0, 0.0, 1.6, 1.7])
        w = trial.trial.pool(a, beta)
        np.testing.assert_allclose(w[[0, 1, 3, 4]], [0.5, 0.5, 0.8, 1.0])
        x = np.zeros(4)
        report = trial.trial.certificate(
            x, x, x + 1, np.array([0.0, 1.0, 0.0, 1.0]), 0.5
        )
        self.assertEqual(report["threshold"], 0.0)
        self.assertEqual(report["gain"], 0.25)
        self.assertLess(report["gap"], 1e-10)
        equal = trial.trial.certificate(x, x, x, x, 0.5)
        self.assertEqual(equal["gain"], 0.5)

    def test_brute_grid(self):
        rng = np.random.default_rng(1577)
        w = np.array(list(combinations_with_replacement(np.linspace(0, 1, 11), 4)))
        for _ in range(25):
            score = np.array([0, 1, 2, 3, 1, 3, 0])
            s, f, y = rng.random((3, len(score)))
            d = trial.trial.certificate(score, s, f, y, 0.0)
            grid = -((s + w[:, score] * (f - s) - y) ** 2).mean(-1)
            self.assertGreaterEqual(d["upper"], grid.max())
            self.assertAlmostEqual(
                d["threshold"], grid[((w == 0) | (w == 1)).all(-1)].max()
            )

    def test_repeated_entry(self):
        use = np.array([0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1], bool)
        expect = {
            "once": [4, 8, 10],
            "initial": [1],
            "entry": [1, 4, 8, 10],
            "delay": [5, 9],
            "twice": [4, 5, 8, 10],
            "neverAgain": [1, 2],
        }
        for k, v in trial.decisions(use).items():
            self.assertEqual(np.flatnonzero(v).tolist(), expect[k])
            for t in range(1, len(use)):
                np.testing.assert_array_equal(v[:t], trial.decisions(use[:t])[k])
