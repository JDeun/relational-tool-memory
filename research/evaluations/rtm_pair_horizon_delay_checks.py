"""Boundary and retraction checks for R895 and R896."""

import unittest

import numpy as np
import rtm_pair_horizon_delay as delay
import rtm_pair_trust_restore as restore


class DelayChecks(unittest.TestCase):
    def test_exhaustion_agrees_with_explicit_scalar_schedules(self):
        scores = np.random.default_rng(89501).normal(size=(128, 8))
        cutoffs = np.array([0.0, 0.05, 0.25, 1.0, 100.0])
        expected = np.stack([delay.primary.schedule(scores, tau) for tau in cutoffs])
        paths = np.concatenate([delay.path(x, cutoffs) for x in scores.reshape(16, 8, 8)], axis=1)
        np.testing.assert_array_equal(paths, expected)

    def test_equal_to_threshold_excludes_candidate(self):
        scores = np.zeros((8, 8))
        scores[0, 0] = 7 / 8
        scores[7, 0] = 7 / 8
        times = delay.path(scores, np.array([np.nextafter(1.0, 0.0), 1.0]))
        np.testing.assert_array_equal(times[0], [0, 8, 8, 8, 8, 8, 8, 0])
        np.testing.assert_array_equal(times[1], [7, 7, 8, 8, 8, 8, 8, 8])

    def test_ambiguous_notice_returns_previous_forecast(self):
        r = np.linspace(0.01, 0.99, 99)
        old = restore.revise(r, 0.75, 0.25, None, 0)
        for flag in (True, False):
            actual = restore.revise(r, 0.75, 0.25, flag, 0.5)
            np.testing.assert_allclose(actual, old, atol=1e-12, rtol=0)
            np.testing.assert_allclose(restore.revise(r, 0.75, 0.25, flag, 0), 0.75 if flag else 0.25)

    def test_new_evidence_can_reverse_strong_prior(self):
        r = np.array([0.1, 0.9])
        z = restore.revise(r, 1.0, 0.0, np.array([True, False]), 0.01)
        self.assertGreater(z[0], 0.8)
        self.assertLess(z[1], 0.2)
        np.testing.assert_array_equal(restore.revise(r, 1.0, 0.0, None, 0.01), r)
