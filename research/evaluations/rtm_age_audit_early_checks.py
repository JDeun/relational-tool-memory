"""Causal stopping and exact timing for a single repair."""

import unittest

import numpy as np
import rtm_age_audit_early_score as score


class TimingTests(unittest.TestCase):
    def test_stop_consumes_prefix_only(self):
        def observed():
            yield False
            yield True
            raise AssertionError("Future reply accessed")

        self.assertEqual(score.early.stop(observed()), 1)
        self.assertEqual(score.early.stop([False] * 4), 3)
        self.assertRaises(ValueError, score.early.stop, [False] * 3)

    def test_repair_timing(self):
        bad = np.ones((1, 4, 6))
        clean = np.zeros((1, 6))
        first = np.arange(1, 5)[None, :]
        hit = np.ones((1, 4))
        np.testing.assert_array_equal(
            score.repair(bad, clean, hit, first), [[1, 0.75, 0.5, 0.25, 0, 0]]
        )
        np.testing.assert_array_equal(
            score.repair(bad, clean, hit * 0.25, first),
            [[1, 0.9375, 0.875, 0.8125, 0.75, 0.75]],
        )
