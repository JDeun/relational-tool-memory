"""R2284–2287. Weighted ties, stopping hazards, and randomized losses."""

import unittest

import numpy as np
import rtm_carry_online_current_matched_alarm as t


class MatchedChecks(unittest.TestCase):
    def test_split_tie(self):
        a = np.array([3.0, 2.0, 2.0, 1.0])
        m = np.array([0.25, 0.125, 0.375, 0.25])
        r = t.boundary(a, m, 0.5)
        self.assertEqual(r, [2, 0.5])
        self.assertEqual(m @ t.conditional(a, r), 0.5)
        self.assertEqual(t.boundary(a, m, 0.25), [2.5, 0.5])
        self.assertEqual(t.boundary(a, m, 0.75), [1.5, 0.5])
        with self.assertRaises(ValueError):
            t.boundary(a, m, 2)

    def test_same_scores(self):
        scores = np.ones((3, 9, 3))
        target = np.array([0.25, 0.25, 0, 0.5])
        rules = t.fit(scores, target)
        p = t.stops(scores, rules)
        np.testing.assert_allclose(p, np.broadcast_to(target, p.shape), atol=1e-13)
        for v in (0, 1):
            target = np.array([v, 1 - v, 0.0, 0.0])
            np.testing.assert_array_equal(
                t.rates(t.stops(scores, t.fit(scores, target))), target
            )

    def test_random_loss_not_blended_forecast(self):
        a = np.broadcast_to([0.5, 0.0, 0.0, 0.5], (384, 9, 4))
        predictions = np.zeros((4, 384, 9, 64))
        predictions[-1] = 1
        risk = t.risk_of_randomized_stop(a, predictions**2)
        np.testing.assert_array_equal(risk, 0.5)

    def test_later_scores_cannot_change_past(self):
        scores = np.random.default_rng(2284).normal(size=(128, 9, 3))
        rules = t.fit(scores, [0.1, 0.25, 0.15, 0.5])
        before = t.stops(scores, rules)
        scores[..., 2] *= -1
        np.testing.assert_array_equal(before[..., :2], t.stops(scores, rules)[..., :2])
