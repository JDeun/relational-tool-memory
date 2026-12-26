"""Analytic and grouping tests for R1648."""

import unittest

import numpy as np
import rtm_trust_repeated_limit as limit


class RepeatedLimitChecks(unittest.TestCase):
    def test_analytic_minimum(self):
        curve = np.tile(np.eye(2), (16, 1, 1))
        for count, z in ((11, 1.7), (5, -1.7), (8, 0.0)):
            y = np.arange(16) < count
            result = limit.envelope([curve], y[None, :], z)
            truth = (count / 16 - 0.5) ** 2 / 4
            self.assertLessEqual(result[0], truth + 1e-15)
            self.assertGreaterEqual(result[1], truth)
            self.assertLessEqual(result[2], result[0])

    def test_joint_constraint(self):
        c = np.tile(np.eye(2), (16, 1, 1))
        labels = np.array([[1.0] * 16, [0.0] * 16])
        witness, upper, _ = limit.envelope([c, c], labels, 3.0)
        self.assertLessEqual(witness, 1e-15)
        self.assertLess(upper, 1e-8)
        self.assertGreater(limit.envelope([c], labels[:1], 3.0)[0], 0.05)

    def test_choose_per_group(self):
        x = np.zeros((3, 128, 2, 3))
        y = np.zeros_like(x)
        x[:, :64, 0] = 0.0001
        y[:, 64:, 1] = 0.0002
        out = limit.summarize([x, y])
        self.assertAlmostEqual(out["either"]["upper"], 0.00045)
        self.assertAlmostEqual(out["block"]["upper"], 0.00015)
        self.assertAlmostEqual(out["until_check"]["upper"], 0.0003)
