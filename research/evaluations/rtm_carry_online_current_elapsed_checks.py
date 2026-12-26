"""Feature isolation and same-path switching checks."""

import unittest

import numpy as np
import rtm_carry_online_current_elapsed_score as score
import torch

trial = score.trial


class Elapsed(unittest.TestCase):
    def test_only_clock_changes(self):
        pairs = torch.arange(5 * 32).reshape(5, 2, 2, 8)
        before = pairs.clone()
        b = trial.time_only(pairs)
        torch.testing.assert_close(b[:, 1, 6], before[:, 0, 1, 6])
        b[:, 1, 6] = before[:, 1, 1, 6]
        torch.testing.assert_close(b, before[:, 1])
        torch.testing.assert_close(pairs, before)

    def test_pre_activation(self):
        raw = np.array([[[1.0, 1.0], [0.5, -0.5]]])
        b = np.array([[1.0, 0.25]])
        same = np.array([True, False])
        d = trial.decompose(raw, b, same)
        np.testing.assert_array_equal(d[:, 0], [[0, 1], [0, 0.75], [0, 0.25]])
        with self.assertRaises(AssertionError):
            trial.decompose(raw, b + 0.01, same)

    def test_same_path(self):
        s = np.zeros((1, 9, 3))
        s[0, 0, 0] = 1
        s[0, 1, 0] = -1
        active = abs(s) > 0
        self.assertEqual(score.switching(s, active, 1e-12), 0)
        s[0, 1, 1] = 0.01
        self.assertEqual(score.switching(s, active, 1e-12), 0)
        active[0, 1, 1] = True
        w = score.review.select.WEIGHT
        self.assertAlmostEqual(score.switching(s, active, 1e-12), w[1] / w[:2].sum())
        self.assertEqual(score.switching(s, active, 0.01), 0)
