import unittest

import numpy as np
import rtm_carry_online_budget_order_penalty as a
import torch


class PenaltyTest(unittest.TestCase):
    def test_cross_validation(self):
        rng = np.random.default_rng(5312)
        x = torch.from_numpy(rng.normal(size=(4, 120, 36)))
        y = x[:, :, 0] + torch.from_numpy(rng.normal(size=(4, 120)))
        stats = x.transpose(1, 2) @ torch.cat((x, y[..., None]), 2)
        model, record = a.select(stats)
        for i in range(4):
            keep = torch.arange(4) != i
            train = x[keep].flatten(0, 1)
            target = y[keep].flatten()
            X = train.T @ train
            for j, p in enumerate(a.GRID):
                coef = (
                    torch.linalg.solve(X + p * torch.diag(X.diag()), train.T @ target)
                    if p is not None
                    else torch.zeros_like(X[0])
                )
                diff = ((x[i] @ coef - y[i]) ** 2 - y[i] ** 2).sum()
                self.assertAlmostEqual(float(diff), record["loss"][i][j], places=9)
        self.assertTrue(model.coefficient.any())
        reduced, _ = a.select(stats, False)
        self.assertFalse(reduced.coefficient[4:].any())

    def test_tie_and_invalid(self):
        folds = torch.zeros((4, 36, 37), dtype=torch.float64)
        model, record = a.select(folds)
        self.assertEqual(record["chosen"], 4)
        self.assertFalse(model.coefficient.any())
        with self.assertRaises(ValueError):
            a.select(folds[:3])
        for invalid in (-1, 0, np.inf, np.nan):
            with self.assertRaises(ValueError):
                a.ObservationOrder(folds[0], penalty=invalid)
