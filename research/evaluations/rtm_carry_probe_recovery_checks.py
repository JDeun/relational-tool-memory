"""Keep past outputs fixed, and interpolate only after a recorded check."""

import unittest

import numpy as np
import rtm_carry_probe_recovery as trial


class RecoveryGateTests(unittest.TestCase):
    def test_ends_and_partial(self):
        p = np.array([0.3, 0.8, 0.6, 0.4, 0.6])
        h = 1 - p
        lag = np.array([-1, 0, 1, 2, 3])
        r = np.array([0.0, 0.0, 0.5, 1.0, 0.0])
        np.testing.assert_allclose(trial.blend(p, h, r, lag), [0.3, 0.8, 0.5, 0.6, 0.6])
        for j in (0, 1):
            a = r.copy()
            a[j] = 0.1
            with self.assertRaises(AssertionError):
                trial.blend(p, h, a, lag)
        for v in (1.1, -0.3, np.nan):
            a = r.copy()
            a[3] = v
            with self.assertRaises(AssertionError):
                trial.blend(p, h, a, lag)

    def test_future_invariance(self):
        lag = np.arange(5)
        p = np.full(5, 0.2)
        h = np.ones(5)
        a = np.array([0.0, 0.5, 0.0, 0.5, 1.0])
        before = trial.blend(p, h, a, lag)
        h[-1] = 0
        a[-1] = 0
        np.testing.assert_array_equal(trial.blend(p, h, a, lag)[:-1], before[:-1])
