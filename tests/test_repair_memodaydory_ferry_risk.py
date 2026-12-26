"""Synthetic tests for the risk accounting used only after primary FERRY grading."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_ferry_risk as risk


class RiskChecks(unittest.TestCase):
    def test_joint(self):
        self.assertEqual(risk.verify(), 720)

    def test_perfect_predictor(self):
        m = F(1, 7), F(2, 7)
        parts = risk.parts(m, F(0), 0, F(0), F(0), m, F(1, 5), 0)
        self.assertEqual(parts["floor"], parts["brier"])
        for k in ("choice", "language", "transport", "calibration"):
            self.assertEqual(parts[k], 0)

    def test_recovery(self):
        m = F(1, 7), F(4, 7)
        t = F(1, 4)
        parts = risk.parts(m, t, 1, t, F(3, 4), m, F(1, 5), 0)
        self.assertLess(parts["transport"], 0)
        self.assertEqual(parts["language"], -parts["transport"])

    def test_ambiguous_binding_flip(self):
        sample = {
            "anchor": [99, 0, 0],
            "old": [[[[1, 0, 0], [1, 1, 1]]]] * 2,
            "binding": [1, 1],
            "requests": [0] * 6,
        }
        law = [0.2, 0.3]
        self.assertEqual(risk.context(sample, 4, law)[1], 1 / 8)
        self.assertEqual(risk.context(sample, 16, law)[1], 7 / 8)
        self.assertEqual(risk.context(sample, 12, law)[1], 1)
