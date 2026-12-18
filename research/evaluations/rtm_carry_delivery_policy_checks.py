"""Check actions under withdrawal, shared action ordering and one verification."""

import unittest

import numpy as np
import rtm_carry_delivery_policy_score as score
import rtm_carry_delivery_review_bound as bound
import torch

run = score.run


class Decisions(unittest.TestCase):
    def test_withdraw_and_tie(self):
        x = torch.zeros((2, 4, 2, 8), dtype=torch.float64)
        x[:, :, 1, 6] = x.new_tensor([[0, 1e-13, 0, 0], [0, 0.01, 0.02, 0.01]])
        s = torch.zeros((2, 4), dtype=x.dtype)
        baseline = run.choose(x, s)
        self.assertEqual(baseline.tolist(), [0, 2])
        s[1, 1] = 1
        self.assertEqual(run.choose(x, s).tolist(), [0, 1])
        self.assertEqual(run.choose(x, s * 0).tolist(), [0, 2])
        order = [2, 1, 3, 0]
        self.assertEqual(order[run.choose(x[:, order], s[:, order])[1]], 1)

    def test_prefix_weights(self):
        choices = np.zeros((12, 2, 16), int)
        choices[7, 0, 4] = 1
        choices[7, 1, 2] = 1
        original = np.array([4, 18])
        z = score.changes(choices, original)
        mass = score.review.trial.scenarios()[-1]
        self.assertAlmostEqual(z["internal"], mass[::16].sum())
        self.assertEqual(z["direct"], 0.0)

    def test_bounds_against_individual_masks(self):
        rng = np.random.default_rng(1909)
        loss = rng.random((4, 256, 8))
        p = score.review.trial.scenarios()[-1]
        row = bound.best(loss, p)
        total = 0.0
        for i in range(16):
            total += min((p[i::16] * risk[i::16].sum(1)).sum() for risk in loss)
        self.assertAlmostEqual(total, row["prefix"])
