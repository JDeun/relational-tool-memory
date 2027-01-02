"""Synthetic latent laws, posterior mixtures and boundary checks for R6891."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_trustshift_check as audit


class TrustShiftCheck(unittest.TestCase):
    def test_latent_state_masses_for_same_independent_and_reversed(self):
        table = audit.joint(((7, 8), (3, 4)))
        # For two positive replies, same targets contribute 2*7*3 and 2*1*1.
        # Opposite targets contribute 2*7*1 and 2*1*3.
        np.testing.assert_array_equal(
            table[:, 3], [[44, 42, 42], [32, 28, 24], [20, 14, 6]]
        )
        np.testing.assert_array_equal(
            table[:, 0], [[44, 2, 2], [32, 4, 8], [20, 6, 14]]
        )
        self.assertEqual(audit.likelihoods(table)[2, 1], (88 * 40, 64 * 64, 40 * 88))

    def test_discount_integrates_both_old_signs(self):
        local, frozen, pooled, discount, fresh = audit.prior_weights(
            (5, 99, 2), (3, 7, 11)
        )
        self.assertEqual(local, (0, 1, 0))
        self.assertEqual(frozen, (5, 0, 2))
        self.assertEqual(pooled, (15, 0, 22))
        self.assertEqual(discount, (51, 98, 121))
        self.assertEqual(fresh, (3, 7, 11))

    def test_exact_threshold_and_no_reuse_of_current_observation(self):
        index = np.array([[1, 0, 0], [15, 0, 0], [8, 3, 3], [8, 4, 4], [8, 4, 0]])
        prob, first = audit.reconstruct(index, ((7, 8), (3, 4)))
        self.assertEqual(first, 4)
        local = np.array(
            [[1 / 8, 1 / 4], [1 / 8, 3 / 4], [7 / 8, 1 / 4], [7 / 8, 3 / 4]]
        )
        np.testing.assert_array_equal(prob[0, 0], local)
        np.testing.assert_array_equal(prob[0, 4], local)
        np.testing.assert_array_equal(prob[1, 4], local)
        self.assertLess(prob[2, 4, 2, 1], 0.5)
        self.assertGreater(prob[3, 4, 2, 1], 0.5)
        self.assertLess(prob[4, 4, 3, 1], 0.5)
        self.assertTrue((prob[..., 2:, 0] > 0.5).all())
        self.assertTrue((prob[..., :2, 0] < 0.5).all())
        with self.assertRaisesRegex(ValueError, "Strong-side"):
            audit.reconstruct(index, ((3, 4), (7, 8)))

    def test_shuffled_grid_numerical_audit_and_corruption(self):
        from rtm_repair_trustshift_policy import RELATIONS, inference, probability

        index = np.array(
            [(i, n, k) for n in range(21) for k in range(n + 1) for i in range(17)]
        )
        np.random.default_rng(19).shuffle(index)
        panels = (((7, 8), (3, 4)), ((5, 6), (2, 3)))
        probs = []
        for quality in panels:
            q = np.array([a / b for a, b in quality])
            probs.append(probability(inference(index, q) @ RELATIONS, q))
        policy = {"index": index, "prob": np.stack(probs)}
        score = {"first": np.array([4, 4])}
        with patch.object(audit, "PANELS", panels):
            result = audit.verify(policy, score)
            self.assertTrue(result["passed"])
            self.assertLessEqual(result["maxError"], 1e-12)
            self.assertEqual(result["checked"], 314160)
            with self.assertRaisesRegex(ValueError, "threshold"):
                audit.verify(policy, {"first": score["first"] + 1})
            policy["prob"][1, 0, 2, 1, 1] += 1e-9
            with self.assertRaisesRegex(ValueError, "forecast"):
                audit.verify(policy, score)
            index[0] = index[1]
            with self.assertRaisesRegex(ValueError, "agreement"):
                audit.verify(policy, score)
