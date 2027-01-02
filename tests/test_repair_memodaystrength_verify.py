"""Synthetic checks for policy-sized assignment bounds and flip diagnostics."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaystrength_score as scoring
import rtm_repair_memodaystrength_verify as verify


def example():
    p = np.arange(64)
    group = p % 3
    action = np.array([0, 2, 1])[group]
    quota = np.bincount(action, minlength=3)
    source = p % 2
    rng = np.random.default_rng(710)
    reports = np.stack([rng.permutation([[0, 0], [0, 1], [1, 0], [1, 1]]) for _ in p])
    target = reports[p, :, source]
    choice = source ^ (p % 4 == 0)
    pred = np.tile(1 - target, (2, 7, 1, 1))
    pred[:, 3 + action, p] = target
    intervention = np.tile(target, (2, 4, 1, 1))
    intervention[:, 0, choice != source] ^= 1
    intervention[:, 1, choice == source] ^= 1
    return (
        {"action": action, "quota": quota},
        {"group": group, "choice": choice},
        {"pred": pred, "intervention": intervention},
        {"source": source, "truth": reports, "target": target},
    )


class StrengthVerifyTest(unittest.TestCase):
    def test_full_replay_and_altered_bound(self):
        routes, ep, lock, truth = example()
        rng = np.random.default_rng(172)
        lock["pred"][1] = rng.integers(2, size=lock["pred"][1].shape)
        score = scoring.summarize(ep, lock, truth, routes)
        panels = {8914: ep, 8917: lock, 8920: routes, 8921: score}
        with (
            patch.object(verify.data, "PINS", {k: str(k) for k in panels}),
            patch.object(verify.data, "read", side_effect=panels.__getitem__),
            patch.object(verify.thin, "read", side_effect=panels.__getitem__),
            patch.object(verify.thin, "labels", return_value=truth),
        ):
            meta, result = verify.report()
            self.assertEqual(meta["run"], 8922)
            np.testing.assert_array_equal(result["reproduced"], True)
            score["maximum"][1] -= 1
            with self.assertRaisesRegex(AssertionError, "maximum"):
                verify.report()

    def test_oracle_matches_all_small_assignments(self):
        rng = np.random.default_rng(331)
        for n in range(1, 8):
            hits = rng.integers(5, size=(n, 3))
            exhaustive = {}
            for actions in product(range(3), repeat=n):
                q = tuple(actions.count(i) for i in range(3))
                feasible = exhaustive.setdefault(q, [])
                feasible.append(sum(hits[i, k] for i, k in enumerate(actions)))
            for quota, totals in exhaustive.items():
                self.assertEqual(
                    verify.bounds(hits, np.array(quota)), (min(totals), max(totals))
                )

    def test_single_action_and_identical_ties(self):
        hits = np.tile([0, 3, 1], (64, 1))
        for quota, total in (([0, 64, 0], 192), ([20, 24, 20], 92), ([0, 0, 64], 64)):
            self.assertEqual(verify.bounds(hits, np.array(quota)), (total, total))
        with self.assertRaisesRegex(ValueError, "Quotas"):
            verify.bounds(hits, np.array([20, 24, 19]))

    def test_policy_bound_differs_from_independent_request_perfection(self):
        # Each policy has four requests. No single action can answer more than two.
        hits = np.tile([2, 2, 2], (64, 1))
        self.assertEqual(verify.bounds(hits, np.array([24, 10, 30])), (128, 128))

    def test_group_reassignment_and_flip_baseline(self):
        routes, ep, lock, truth = example()
        row = verify.audit(
            lock["pred"][0],
            lock["intervention"][0],
            ep["group"],
            routes["action"],
            routes["quota"],
            ep["choice"] == truth["source"],
            truth,
        )
        self.assertEqual(row["hits"][0], 256)
        self.assertEqual(row["maximum"], 256)
        self.assertEqual(row["minimum"], 0)
        self.assertEqual(row["conflict"][0], 128)
        self.assertEqual(row["hits"][4], 4 * (22**2 + 2 * 21**2) / 64)
        np.testing.assert_array_equal(row["flip"], [[64, 0], [0, 192]])
        self.assertTrue(row["passed"])

    def test_mismatched_locked_allocation_is_rejected(self):
        routes, ep, lock, truth = example()
        routes["action"][[0, 1]] = routes["action"][[1, 0]]
        panels = {8914: ep, 8917: lock, 8920: routes}
        with (
            patch.object(verify.data, "read", side_effect=panels.__getitem__),
            patch.object(verify.thin, "read", side_effect=panels.__getitem__),
            patch.object(verify.thin, "labels", return_value=truth),
            self.assertRaisesRegex(AssertionError, "action"),
        ):
            verify.report()
