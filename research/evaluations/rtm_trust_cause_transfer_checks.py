"""Check the invariants of a transfer that changes only the active cause odds."""

import unittest

import numpy as np
import rtm_trust_cause_transfer as trial


class CauseTransfer(unittest.TestCase):
    def test_no_separation_without_support(self):
        p = np.eye(4)
        x = np.stack((p * 0.25, p * 0.75), -1)
        np.testing.assert_array_equal(trial.cause_only(x, x), x)

    def test_margins_and_gradual_change(self):
        p = np.array([[0.4, 0.1, 0.1, 0.4], [0.1, 0.45, 0.05, 0.4]])
        q = np.array([0.9, 0.8, 0.2, 0.1])
        x = np.stack((p * (1 - q), p * q), -1)
        v = trial.cause_only(x[:1], x[1:])
        np.testing.assert_allclose(v.sum(-1), [[0.4, 0.18, 0.02, 0.4]])
        np.testing.assert_allclose(v[0, :, 1] / v[0].sum(-1), q)
        np.testing.assert_allclose(v[..., 1].sum(-1) - x[0, :, 1].sum(), 0.048)

    def test_changed_conditional_rejected(self):
        p = np.full((6, 4, 2), 0.125)
        y = p.copy()
        y[0, 2] += [0.01, -0.01]
        with self.assertRaises(AssertionError):
            trial.cause_only(p, y)
