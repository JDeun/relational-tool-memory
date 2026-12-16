"""Tests for sequential alarms and timing of the first decision."""

import unittest

import numpy as np
import rtm_age_evidence as evidence


class EvidenceTests(unittest.TestCase):
    def test_conditional_means(self):
        result = evidence.check()
        self.assertEqual(result["paths"], 256)
        self.assertLessEqual(result["everNull"], 0.1)

    def test_gate_is_causal(self):
        bf = np.array([[1.0, 12.0, 4.0, 20.0, 1.0], [1.0, 1.0, 9.0, 10.0, 2.0]])
        before = np.array([[1.0, 0.6, 0.2, 0.8, 0.7], [1.0, 0.7, 0.8, 0.4, 0.1]])
        full = evidence.decisions(bf, before)
        for t in range(1, bf.shape[1]):
            subset = evidence.decisions(bf[:, :t], before[:, :t])
            for k, v in full.items():
                np.testing.assert_array_equal(subset[k], v[:, :t])
        np.testing.assert_array_equal(full["first10"][:, :-1], full["lag10"][:, 1:])
        self.assertFalse(full["lag10"][:, 0].any())

    def test_count_once(self):
        state = np.array([[0, 1, 1, 3, 3]] * 4 + [[0] * 5])
        alerts = np.arange(5) >= np.array([0, 2, 4, 5, 3])[:, None]
        r = evidence.alarm(alerts, state)
        for k in ("stableAlerts", "detected", "premature", "late", "miss"):
            self.assertEqual(r[k], 1)
        self.assertEqual(r["medianDelay"], 1.0)
