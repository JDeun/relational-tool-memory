"""Controlled tests for joint state substitutions."""

import unittest

import numpy as np
import rtm_retention_calibration as calibration
import rtm_retention_split_score as score


class JointDecisions(unittest.TestCase):
    def test_change_only(self):
        off = np.array([[0.0, 0.1], [0.0, 0.2], [0.7, 0.0]])
        on = np.array([[0.1, 0.0], [0.3, 0.0], [0.0, 0.6]])
        pair = off, on
        self.assertAlmostEqual(score.split.combine(pair, 0), 0.6)
        self.assertAlmostEqual(score.split.combine(pair, 15), 0.3)
        self.assertAlmostEqual(score.split.combine(pair, 4), 0.9)
        self.assertAlmostEqual(score.split.combine(pair, 1), 0.7)

    def test_missing_support(self):
        off = np.array([[0.0, 0.0], [0.0, 0.0], [0.7, 0.3]])
        on = np.array([[0.25, 0.25], [0.2, 0.3], [0.0, 0.0]])
        for mask in range(16):
            self.assertAlmostEqual(
                score.split.combine((off, on), mask), 0.3 if mask & 1 else 0.55
            )

    def test_attribution(self):
        rng = np.random.default_rng(96901)
        effects = rng.normal(size=(4, 8))
        losses = np.array(
            [
                -sum([effects[j] for j in range(4) if i & (1 << j)], np.zeros(8))
                for i in range(16)
            ]
        )
        parts, _ = score.attribution(losses)
        np.testing.assert_allclose(parts, effects, rtol=0, atol=1e-12)

    def test_unseen_context(self):
        x = np.array([0.1, 0.3])
        _, _, pred = calibration.fit(
            x,
            np.ones(2),
            x,
            np.zeros(2),
            np.array([0.2, 0.2, 0.9]),
            np.array([0, 1, 0]),
        )
        np.testing.assert_allclose(pred, [0.2, 0, 0.3])
