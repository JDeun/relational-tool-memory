"""Analytic controls for the four-audit binary source experiment."""

import unittest

import numpy as np
from rtm_repair_memofreshaudit_replay import replay


class FreshAuditReplayTest(unittest.TestCase):
    def test_conservation_and_constant_policies(self):
        result = replay()
        self.assertEqual(result.shape, (2, 6, 3))
        self.assertEqual(result.dtype, np.float64)
        self.assertTrue((result >= 0).all())
        np.testing.assert_allclose(result.sum(axis=2), 1, atol=1e-15, rtol=0)
        for env in result:
            np.testing.assert_array_equal(env[4], [0, 0.5, 0.5])
            np.testing.assert_array_equal(env[5], [1, 0, 0])

    def test_independent_new_regime(self):
        shifted = replay()[1]
        # One fresh audit and an independent report agree if both outcomes
        # match their regime's usual direction or both go against it.
        agree = 0.9**2 + 0.1**2
        np.testing.assert_allclose(shifted[0], [0, agree, 1 - agree])
        np.testing.assert_array_equal(shifted[2], [1, 0, 0])
        # Assuming continuity amounts to majority vote over four audits.
        # Three unanimous old audits dictate an independent random answer.
        # Otherwise agreement with the fresh audit breaks the old 2-1 split.
        unanimous = 0.9**3 + 0.1**3
        split = (1 - unanimous) / 2
        np.testing.assert_allclose(
            shifted[1],
            [split, unanimous / 2 + split * agree, unanimous / 2 + split * (1 - agree)],
        )

    def test_four_audits_on_one_side_of_boundary(self):
        result = replay()
        # Four observations from one source give a binomial majority with
        # abstention on ties. A subsequent switch can reverse the majority.
        tie = 6 * 0.9**2 * 0.1**2
        right = 0.9**4 + 4 * 0.9**3 * 0.1
        wrong = 0.1**4 + 4 * 0.1**3 * 0.9
        for i, policy, p in ((0, 3, 0.9), (1, 3, 0.9), (0, 2, 0.98 * 0.9 + 0.02 * 0.1)):
            expected = [tie, p * right + (1 - p) * wrong, p * wrong + (1 - p) * right]
            np.testing.assert_allclose(result[i, policy], expected, atol=1e-15, rtol=0)

    def test_rare_switch_keeps_majority_rule_with_three_old_audits(self):
        # Even three unanimous old audits followed by a contrary check
        # leave enough confidence to use the old majority.
        old_good = 0.9**3 / (0.9**3 + 0.1**3)
        new_good = 0.98 * old_good + 0.02 * (1 - old_good)
        posterior = 0.1 * new_good / (0.1 * new_good + 0.9 * (1 - new_good))
        self.assertGreater(0.1 + 0.8 * posterior, 0.7)
        slow = replay()[0]
        np.testing.assert_array_equal(slow[0], slow[1])
