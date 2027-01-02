"""Onset, withdrawal and time direction checks for the paired return analysis."""

import unittest

import numpy as np
import rtm_record_early_reuse as study


class EarlyReuseChecks(unittest.TestCase):
    def test_zero_signal(self):
        alpha = np.array([0.0, 0.4, 1.0])
        keep = np.array([0.8, 0.1, 0.15])
        drop = 1 - keep
        p, a = study.task.combine(alpha, np.zeros(3), keep, drop)
        np.testing.assert_array_equal(alpha, a)
        np.testing.assert_allclose(p, [0.8, 0.42, 0.85])

    def test_post_return_windows(self):
        phase = np.array([[0, 1, 3, 3, 3, 3, 3, 3], [0, 2, 2, 4, 4, 4, 4, 4]])
        x, y = study.delay.split(phase, 3)
        self.assertEqual((x.sum(), y.sum()), (4, 2))
        self.assertFalse((x & y).any())
        np.testing.assert_array_equal(x | y, phase == 3)

    def test_shrink_and_mask(self):
        d = np.array([0.0, 0.5, 0.75, 0.25, 1.0, 1.0, 0.5])
        np.testing.assert_allclose(
            study.shrink(d, 1), [1.0, 0.5, 0.5, 1.0, 0.0, 1.0, 1.0]
        )
        np.testing.assert_allclose(
            study.shrink(d, 4), [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0]
        )

    def test_prefix_only(self):
        d = np.random.default_rng(1029).uniform(size=(3, 16))
        expected = study.shrink(d, 4)
        for n in range(1, d.shape[1]):
            np.testing.assert_array_equal(study.shrink(d[:, :n], 4), expected[:, :n])
        np.testing.assert_array_equal(
            study.shrink(np.zeros_like(d), 1), np.ones_like(d)
        )
