"""Boundary cases for feedback claims, reversals and exact abstention."""

import unittest

import numpy as np
from rtm_repair_memodayloopfit_score import decisions
from rtm_repair_memodayloopfit_seal import seal


class Decisions(unittest.TestCase):
    def test_gates_are_separate(self):
        gain = np.full((2, 3, 18), 8.0)
        ci = np.ones((2, 3, 18, 2))
        ci[..., 1] = 10.0
        gain[0, 1, 14] = 0.99
        ci[1, 0, 15, 0] = 0
        out = decisions(gain, ci)
        np.testing.assert_array_equal(out["better"], [True, True])
        np.testing.assert_array_equal(out["feedback"], [False, True])
        np.testing.assert_array_equal(out["internal"], [True, False])
        gain[1, 2, 6] = -1.01
        self.assertFalse(decisions(gain, ci)["better"][1])

    def test_feedback_must_not_rewrite_history(self):
        grid = np.zeros((18, 3, 3, 16, 16), np.float32)
        rows = [{"grid": grid}] * 2
        policy = {
            k: np.zeros((512, 3, 2, 4, 32), np.uint8) for k in ("indices", "prior")
        }
        seal(rows, policy)
        grid[10, 1, 0, 8, 7] = 1
        with self.assertRaises(AssertionError):
            seal(rows, policy)
        grid.fill(0)
        policy["indices"][0, 2, 1, 3, 4] = 1
        with self.assertRaises(AssertionError):
            seal(rows, policy)

    def test_unknown_arms_and_invalid_intervals(self):
        with self.assertRaises(ValueError):
            decisions(np.zeros((2, 3, 17)), np.ones((2, 3, 17, 2)))
        with self.assertRaises(ValueError):
            decisions(np.zeros((2, 3, 18)), np.full((2, 3, 18, 2), np.nan))
