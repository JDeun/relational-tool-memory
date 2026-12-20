"""Synthetic checks of R5636 attenuation and path-wise calibration."""

import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_strength as m
import rtm_carry_online_budget_confirmation_source_transfer as transfer


class SourceStrength(unittest.TestCase):
    def setUp(self):
        self.fitted = np.array([0.18, 0.25])
        self.actual = np.array([0.13, 0.27])
        self.cost = 0.0015

    def test_all_attenuations_against_r5635(self):
        rng = np.random.default_rng(35)
        joint = rng.random((41, 5, 2))
        joint /= joint.sum()
        p = rng.random(len(joint))
        scores, calibration = m.measure(joint, p, self.fitted, self.actual, self.cost)
        self.assertEqual(scores.shape, (3, 6, 6))
        self.assertEqual(calibration.shape, (6, 4))
        self.assertEqual(m.FIELDS, transfer.FIELDS)
        for score, value in zip(scores, (1.0, 0.5, 0.0), strict=True):
            ref, _ = transfer.score(
                joint, 0.5 + value * (p - 0.5), self.fitted, self.actual, self.cost
            )
            np.testing.assert_allclose(score, ref, rtol=0, atol=1e-14)
        np.testing.assert_allclose(scores[2, :, 0], 0.25)

    def test_analytic_interior_and_clipped_optima(self):
        high = np.array([0.4, 0.625, 0.9])
        weight = np.array([0.2, 0.5, 0.3])
        joint = (weight[:, None] * np.column_stack((1 - high, high)))[None]
        scores, calibration = m.measure(
            joint, [0.75], self.fitted, self.actual, self.cost
        )
        self.assertEqual(scores.shape, (3, 4, 6))
        np.testing.assert_allclose(calibration[:, 0], 0.25**2)
        np.testing.assert_allclose(calibration[1:, 1], 0.25 * (high - 0.5))
        np.testing.assert_allclose(calibration[1:, 2], [0, 0.5, 1])
        self.assertAlmostEqual(calibration[0, 2], 4 * (weight @ high - 0.5))
        self.assertNotAlmostEqual(calibration[0, 2], weight @ calibration[1:, 2])
        for j, p in enumerate((0.5, 0.625, 0.75)):
            risk = high[j] * (1 - p) ** 2 + (1 - high[j]) * p**2
            self.assertAlmostEqual(calibration[j + 1, 3], risk)
        self.assertTrue((calibration[:, 3] <= scores[..., 0] + 1e-14).all())

    def test_zero_signal_and_strict_probe_tie(self):
        joint = np.ones((2, 3, 2)) / 12
        scores, calibration = m.measure(
            joint, [0.5, 0.5], [0.25, 0.75], self.actual, 0.0625
        )
        np.testing.assert_array_equal(calibration[:, :3], 0)
        np.testing.assert_array_equal(calibration[:, 3], 0.25)
        np.testing.assert_array_equal(scores[..., 2], 0)
        np.testing.assert_array_equal(scores[..., 0], scores[..., 1])

    def test_random_budget_is_shared_across_paths(self):
        joint = np.zeros((2, 3, 2))
        joint[0, 0] = [0.1, 0.1]
        joint[1, 1] = [0.2, 0.1]
        joint[1, 2] = [0.1, 0.4]
        score, _ = m.measure(joint, [0.5, 0.99], [0.25, 0.75], self.actual, self.cost)
        risk, _, rate, _, random, always = score[0].T
        np.testing.assert_allclose(rate, [0.2, 1, 0, 0])
        np.testing.assert_allclose(random, 0.8 * risk + 0.2 * always)
        self.assertFalse(np.allclose(random, (1 - rate) * risk + rate * always))
        np.testing.assert_allclose(score[2, :, 2], 1)

    def test_reject_invalid_inputs_and_undefined_paths(self):
        p = np.array([0.4, 0.7])
        joint = np.ones((2, 3, 2)) / 12
        bad = joint.copy()
        bad[:, 1] += bad[:, 2]
        bad[:, 2] = 0
        for law, forecast, actual in (
            (bad, p, self.actual),
            (joint * 0.5, p, self.actual),
            (joint, p[:, None], self.actual),
            (joint, p + 1, self.actual),
            (joint, p, [np.nan, 0.3]),
        ):
            with self.assertRaises(ValueError):
                m.measure(law, forecast, self.fitted, actual, self.cost)
