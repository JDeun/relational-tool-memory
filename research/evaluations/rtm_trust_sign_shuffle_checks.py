"""Tests of sign trajectories and exact stratified averages."""

import unittest

import numpy as np
import rtm_trust_sign_shuffle as trial


class ShuffleChecks(unittest.TestCase):
    def test_assignment(self):
        draws, exact = trial.shuffle(2, 100)
        np.testing.assert_array_equal(draws // 8, np.tile(np.arange(64) // 8, (100, 1)))
        np.testing.assert_allclose(exact.sum(1), 1)
        np.testing.assert_array_equal(
            exact > 0, np.arange(64)[:, None] // 8 == np.arange(64) // 8
        )
        bonus = np.eye(64)
        row, _ = trial.perm.stats(bonus, draws, exact)
        self.assertEqual(row["expected"], 1 / 8)
        self.assertEqual(row["advantage"], 7 / 8)

    def test_three_steps_follow_single_donor(self):
        control = np.zeros((3, 64, 64, 4, 2))
        control[:, :, :, 0, 1] = np.array([0, 0.5, 1])[:, None, None]
        control[:, :, :, 0, 0] = 1 - control[:, :, :, 0, 1]
        actual = control[1].copy()
        sign = np.zeros((64, 3), int)
        sign[0] = [1, -1, 1]
        actual[0, 16:32] = control[2, 0, 16:32]
        actual[0, 32:48] = control[0, 0, 32:48]
        actual[0, 48:] = control[2, 0, 48:]
        y = np.zeros((64, 64))
        y[1, 16:32] = y[1, 48:] = 1
        gains = trial.gains(control, sign, actual, y)
        self.assertEqual(gains[1, 0], 3 / 16)
        self.assertEqual(gains[0, 0], -5 / 16)
        np.testing.assert_array_equal(gains[:, 1:], 0)
        with self.assertRaises(AssertionError):
            trial.gains(control, -sign, actual, y)
