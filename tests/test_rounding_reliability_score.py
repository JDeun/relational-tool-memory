"""Audit R5773 scalar costs, registration gates and independent sampling units."""

import unittest

import numpy as np
import rtm_rounding_reliability_score as trial


class ReliabilityScore(unittest.TestCase):
    def test_paired_design(self):
        rng = np.random.default_rng(11)
        losses = rng.random((3, 12, 20))
        shifts = rng.normal(size=(3, 1, 20))
        for a, b in zip(
            trial.paired(losses, 5), trial.paired(losses + shifts, 5), strict=True
        ):
            np.testing.assert_allclose(a, b, atol=1e-14)
        diffs = losses[1, 1] - losses[1, 8]
        expected = sum(np.var(g, ddof=1) / 5 for g in np.split(diffs, 4)) ** 0.5 / 4
        self.assertAlmostEqual(trial.paired(losses, 5)[1][1, 1], expected)

    def test_gate_uses_best_direct_and_every_arm(self):
        a = np.ones((5, 12)) * 0.10
        a[:, 8] = 0.08
        a[1, 6] = 0.08099
        a[2, 9] = 0.079
        a[3, 10] = 0.08002
        ok = np.array([True, True, True, True, False])
        _, passed = trial.decision(a, ok)
        np.testing.assert_array_equal(passed, [True, False, False, False, False])

    def test_native_pair_expectation(self):
        with (
            np.load(trial.DEST.with_suffix(".npz")) as score,
            np.load(trial.exp.DEST.with_suffix(".npz")) as pred,
        ):
            per = score["perPair"]
            choices = pred["choices"]
            # Reconstruct the mixture directly without conditioning on the two strata.
            same = np.eye(8, dtype=bool).ravel()
            for rate in np.unique(score["rates"]):
                weights = np.where(same, rate / 8, (1 - rate) / 56)
                loss = per[:, :, 0] @ weights
                subset = score["rates"] == rate
                np.testing.assert_allclose(
                    score["obs"][:, :, :, 0][:, :, subset],
                    loss[choices[:, :, subset]],
                    atol=1e-12,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    score["ideal"][subset], loss.min(), atol=1e-12, rtol=0
                )
            self.assertTrue(np.all(score["obs"][..., 0] + 1e-12 >= score["ideal"]))
            np.testing.assert_allclose(
                score["obs"][..., 0],
                score["obs"][..., 3] + 0.02 * score["obs"][..., 2],
                rtol=0,
                atol=1e-12,
            )
