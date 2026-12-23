"""Synthetic SQL integration and exact repeated-probe posteriors."""

import unittest
from math import comb
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaymigration_audit as audit
import rtm_repair_memodaymigration_data as data
import rtm_repair_memodaymigration_policy as policy


class MigrationAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obs = data.design(3, 50, 51, 52)
        cls.lock = policy.execute(cls.obs)

    def test_synthetic_policy_integration_without_labels_or_tree_solver(self):
        with (
            patch.object(
                audit.sql, "labels", side_effect=AssertionError("No outcomes")
            ),
            patch.object(policy, "posterior", side_effect=AssertionError("No solver")),
            patch.object(policy, "plan", side_effect=AssertionError("No planner")),
        ):
            counts = audit.check(self.obs, self.lock)
        np.testing.assert_array_equal(counts, [4032, 1512])

    def test_three_probes_of_one_address_condition_on_a_single_source(self):
        # Opposed historical reports make every source equally likely.
        h = np.zeros((1, 8, 8, 2), dtype=bool)
        h[..., 1] = True
        changed = np.ones((1, 8, 8), dtype=bool)
        picks = np.zeros((3, 1, 6, 8, 3), dtype=np.int64)
        replies = np.ones_like(picks, dtype=bool)
        replies[1, ..., 0] = False
        replies[2] = False
        posterior = audit._posterior(h, changed, picks, replies)
        np.testing.assert_allclose(posterior[..., 1:], 0.5, rtol=0, atol=1e-14)
        for regime, errors in enumerate((0, 1, 3)):
            yes, no = comb(21, 6 - errors), comb(21, 3 + errors)
            np.testing.assert_allclose(
                posterior[regime, ..., 0], yes / (yes + no), rtol=0, atol=1e-14
            )

    def test_latent_update_affects_only_changed_related_addresses(self):
        h = np.ones((1, 8, 8, 2), dtype=bool)
        changed = np.zeros((1, 8, 8), dtype=bool)
        changed[..., :4] = True
        picks = np.zeros((3, 1, 6, 8, 3), dtype=np.int64)
        posterior = audit._posterior(h, changed, picks, np.ones_like(picks, dtype=bool))
        self.assertTrue((posterior[:, :, :4, :, 1:4] > 0.5).all())
        np.testing.assert_allclose(posterior[:, :, 4:, :, 1:4], 0.5)
        np.testing.assert_allclose(posterior[..., 4:], 16 / 17)

    def test_reject_corrupted_route_and_sql_rows(self):
        for key, index in (
            ("actions", (1, 0, 0, 3, 1)),
            ("actions", (2, 2, 6, 4, 2)),
            ("observed", (0, 1, 4, 5, 1, 2)),
            ("observed", (2, 0, 3, 2, 2, 0)),
            ("trees", (2, 3, 2, 0)),
            ("pred", (0, 2, 5, 4)),
        ):
            corrupt = self.lock[key].copy()
            corrupt[index] ^= 1
            with self.subTest(key=key, index=index), self.assertRaises(AssertionError):
                audit.check(self.obs, self.lock | {key: corrupt})
        for arm, picks in ((2, [2, 2, 3]), (4, [0, 1, 2])):
            corrupt = self.lock["actions"].copy()
            corrupt[0, 0, arm, 0] = picks
            with self.assertRaises(AssertionError):
                audit.check(self.obs, self.lock | {"actions": corrupt})

    def test_every_probability_arm_is_checked(self):
        for method in range(7):
            prob = self.lock["prob"].copy()
            prob[2, 1, method, 63] = 0.1234567
            with self.subTest(method=method), self.assertRaises(AssertionError):
                audit.check(self.obs, self.lock | {"prob": prob})
