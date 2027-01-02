"""Synthetic branch, scoring and bootstrap checks for R8386–87."""

import unittest

import numpy as np
from rtm_repair_memodaypair_policy import freeze
from rtm_repair_memodaypair_score import _compare, evaluate
from rtm_repair_memomatrix_data import simulate


class DayPairScore(unittest.TestCase):
    def test_frozen_tree_routing_and_scores(self):
        n = 23
        raw = simulate(54112, n, True)
        logits = np.random.default_rng(187).normal(size=(2, n, 21, 4, 7, 4))
        # Maximum remains distinguishable when naive float32 would tie.
        logits[0, 0, 0, 0, 0] = [0, 1e-11, 0, 0]
        policy = freeze(raw["a"], raw["h"], logits)
        self.assertTrue((policy["first"][:, None] != policy["second"]).all())
        self.assertTrue((np.ptp(policy["second"], axis=1) > 0).any())
        self.assertTrue((np.diff(policy["ceiling"]) <= 1e-12).all())
        z = evaluate(raw, policy)
        self.assertEqual(z["decision"].shape, (2, 3, n, 4, 4, 10))
        self.assertEqual(z["decision"][0, 2, 0, 0, 0, 0], 1)
        for i in range(n):
            for fork, y in enumerate(raw["y"][i]):
                r = y[policy["first"][i]]
                s = y[policy["second"][i, r]]
                np.testing.assert_array_equal(z["receipt"][i, fork], [r, s])
                for stage, branch in enumerate((5 + 4 * r + s, 1 + r, 0)):
                    decision = z["decision"][:, stage, i, fork]
                    np.testing.assert_array_equal(
                        decision[..., :7], logits[:, i, branch].argmax(-1)
                    )
                    correct = decision == y[None, 4:, None]
                    np.testing.assert_array_equal(
                        correct.mean(axis=1), z["byGroup"][:, stage, i, fork]
                    )
                    # For point predictions the Brier loss is two per wrong day.
                    np.testing.assert_array_equal(
                        z["byGroupBrier"][:, stage, i, fork, 7:9],
                        2 * (~correct[..., 7:9]).mean(axis=1),
                    )
        np.testing.assert_array_equal(z["copy"][..., 7], 1)
        np.testing.assert_allclose(
            z["exceptionDelta"],
            z["byException"][:, 0, :2, 1, 0] - z["byException"][:, 1, :2, 1, 0],
        )
        policy["second"][0, 2] = policy["first"][0]
        with self.assertRaises(ValueError):
            evaluate(raw, policy)

    def test_bootstrap_resamples_exception_denominators_and_direct_maximum(self):
        n = 11
        rng = np.random.default_rng(533)
        hits = rng.random((2, 3, n, 4, 4, 10)) < 0.5
        flags = np.arange(4)[None, :] <= np.arange(n)[:, None] % 4
        z = _compare(hits, flags)
        draws = np.random.default_rng(838304).integers(n, size=(4096, n))
        for j in range(2):
            after = hits[j, 0].mean(axis=(1, 2))[draws].mean(axis=1)
            before = hits[j, 1, ..., 0].mean(axis=(1, 2))[draws].mean(axis=1)
            direct = after[:, [1, 2, 7, 8, 9]].max(axis=1)
            rival = np.column_stack((after[:, 3:7], before, direct))
            diff = after[:, :1] - rival
            np.testing.assert_allclose(
                z["interval"][j],
                np.percentile(diff, [2.5, 97.5], axis=0).T,
                atol=1e-12,
            )
            for fork in range(2):
                gain = np.subtract(
                    hits[j, 0, :, fork, :, 0],
                    hits[j, 1, :, fork, :, 0],
                    dtype=np.int64,
                )
                sampled = (gain * flags)[draws].sum((1, 2)) / flags[draws].sum((1, 2))
                np.testing.assert_allclose(
                    z["exceptionInterval"][j, fork],
                    np.percentile(sampled, [2.5, 97.5]),
                    atol=1e-12,
                )

    def test_independent_statistical_gates(self):
        n = 8
        flags = np.ones((n, 4), bool)
        hits = np.zeros((2, 3, n, 4, 4, 10), bool)
        # Both models improve overall. The first ties a direct control.
        # The second loses recalled exceptions when those remain valid.
        hits[:, 0, ..., 0] = True
        hits[0, 0, ..., 9] = True
        hits[1, 0, :, 1, :, 0] = False
        hits[1, 1, :, 1, :, 0] = True
        z = _compare(hits, flags)
        np.testing.assert_array_equal(z["improved"], [True, True])
        np.testing.assert_array_equal(z["selective"], [True, False])
        np.testing.assert_array_equal(z["internal"], [False, True])
