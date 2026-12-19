"""Checks for normal-vs-transient acquisition and paired prefix equality."""

import unittest

import numpy as np
import rtm_recovery_verification_score as score


class RecoveryVerification(unittest.TestCase):
    def test_binary_variance(self):
        joint = np.zeros((3, 2, 2))
        joint[0, 0, 0] = joint[1, 1, 0] = 0.5
        self.assertAlmostEqual(score.policy.metrics(joint)["normal"], 0.25)
        self.assertAlmostEqual(score.policy.metrics(joint)["value"], 0.0)
        self.assertAlmostEqual(
            score.policy.metrics(np.ones_like(joint) / 12)["normal"], 0.0
        )

    def test_common_choices(self):
        times = np.tile(np.arange(8), (4, 2, 16, 1))
        replies = np.zeros_like(times)
        times[0, 0, 0, 3:] += 2
        with self.assertRaises(AssertionError):
            score.divergence(times, replies)
        replies[0, 0, 0, 2] = 1
        self.assertEqual(score.divergence(times, replies)[0, 0], 2)

    def test_constant_opportunities(self):
        values = np.full((128, 32), 0.25)
        prices = score.policy.prices(values)
        self.assertEqual(prices.shape, (32, 9))
        np.testing.assert_array_equal(prices[:24, 8], 0.25)
