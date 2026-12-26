"""Regression tests for deleting past log odds with changing causes."""

import unittest

import numpy as np
import rtm_carry_expiry as study
import rtm_carry_state_checks as dense


class ExpiryTests(unittest.TestCase):
    def test_constant_cause_rolling_total(self):
        s = np.random.default_rng(1568).normal(size=(3, 5, 64, 3))
        for age in study.AGES:
            diff = study.expire(s, age)
            total = np.stack(
                [s[..., max(0, t + 1 - age) : t + 1, :].sum(-2) for t in range(64)],
                axis=-2,
            )
            np.testing.assert_allclose(diff.cumsum(-2), total, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(study.expire(s, 64), s)
        for invalid in (0, -1, 65):
            with self.assertRaises(AssertionError):
                study.expire(s, invalid)

    def test_future_and_boundaries(self):
        s = np.random.default_rng(1569).normal(size=(2, 3, 64, 3))
        alt = s.copy()
        alt[:, 0] = 0
        alt[:, :, 41:] += 300
        for age in study.AGES:
            np.testing.assert_array_equal(
                study.expire(s, age)[:, 1:, :41], study.expire(alt, age)[:, 1:, :41]
            )

    def test_subtraction_leaves_a_trace_after_a_transition(self):
        *_, row, s = dense.inputs(5, 16)
        scores = np.zeros_like(s)
        scores[0, 5, 1] = 1
        diff = study.expire(scores, 4)
        np.testing.assert_array_equal(diff.sum(1), 0)
        pred = study.replay.state.kernel(row, diff)[2][..., 1].sum(-1)
        np.testing.assert_array_equal(pred[0, :5], pred[1, :5])
        self.assertGreater(abs(pred[0, 9:] - pred[1, 9:]).max(), 1e-9)
