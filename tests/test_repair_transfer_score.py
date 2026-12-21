"""Branch-wise comparisons for the fixed transfer study. No ticket keys."""

import unittest

import numpy as np
import rtm_repair_cause_limit as limit
import rtm_repair_transfer_score as score
import rtm_repair_transfer_trust as trust
import rtm_repair_transfer_verify as verify


class TestTransfer(unittest.TestCase):
    def test_branch_mixture(self):
        rng = np.random.default_rng(11)
        # Two possible outcomes in each of three classes, with a non-uniform
        # context distribution, an asymmetric policy and tied predictions.
        c = {
            "kind": np.repeat(np.arange(3), 2),
            "answers": rng.integers(2, size=(8, 6)),
        }
        z = {"target": rng.integers(2, size=(7, 6))}
        b = {"policy": rng.dirichlet(np.arange(1, 9), size=(5, 7))}
        v = {"index": rng.integers(0, 9, size=(4, 17, 7))}
        w = np.arange(1, 15).reshape(7, 2)
        weights = np.tile(w, (1, 3))
        corr = rng.integers(-2, 3, size=(2, 2, 12, 9)) / 2
        cost = 0.61375 + 0.21375 * corr[..., None] * np.array([1, -1])
        first = score.aggregate(c, z, b, v, weights, cost)
        second = verify.recompute(c, z, b, v, corr, weights / weights.sum())
        np.testing.assert_allclose(first, second, rtol=0, atol=1e-13)
        paid = 0
        for i, t, j in np.ndindex(7, 6, 8):
            receipt = 1 + 2 * j + c["answers"][j, t]
            row = v["index"][3, receipt, i]
            paid += (
                b["policy"][-1, i, j]
                * weights[i, t]
                * cost[0, 1, -1, row, z["target"][i, t]]
            )
        self.assertAlmostEqual(first[0, 1, -1, -1, 0], paid / weights.sum())

    def test_counterbalanced_reliability(self):
        c = limit.support.report()[1]
        context, w, y = limit.evidence(c, True)
        weak, strong = trust.split({"context": context, "weight": w, "target": y})
        for row, r in ((weak, 0.2), (strong, 0.8)):
            for k in range(3):
                mask = c["kind"] == k
                match = context[:, 3, None] == y[:, mask]
                self.assertAlmostEqual(
                    (row[:, mask] * match).sum() / row[:, mask].sum(), r
                )
                self.assertAlmostEqual(row[:, mask].sum() / w.sum(), 1 / 6)

    def test_no_free_choice_of_reference(self):
        rate = np.full((2, 2, 12, 5, 6, 4), 0.60)
        rate[:, :, 0, :, -1] = 0.66
        rate[:, :, 0, 1:3, 1] = 0.661
        rate[:, :, 0, 3:, 2] = 0.661
        outcome = score.gates(rate)
        self.assertFalse(outcome[:, :, 0].any())
        self.assertTrue(outcome[:, :, 1:].all())
        rate[:, :, 3, 2, -1, 3] = 0.682
        self.assertFalse(score.gates(rate)[:, :, -1].any())
