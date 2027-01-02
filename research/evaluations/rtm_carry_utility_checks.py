"""Block boundaries, gradients and objective identities."""

import unittest

import numpy as np
import rtm_carry_blocks as blocks
import rtm_carry_utility_fit as train
import torch


class UtilityChecks(unittest.TestCase):
    def test_boundary(self):
        idle = np.zeros((5, 2))
        paths = np.zeros((5, 2, 5, 5, 2))
        paths[2:, 0, 0, 1, 0] = 0.3
        paths[2:, 1, 1, 2, 0] = 0.2
        for i in range(2, 5):
            paths[i, 0, 2, i, 0] = 0.5
        table = torch.tensor(blocks.crop(*blocks.study.indicator(idle, paths), 2, 3))[
            None
        ]
        scores = torch.zeros(1, 3, 3, dtype=torch.float64, requires_grad=True)
        p = train.fit.intervals(scores, table)
        torch.testing.assert_close(p, torch.tensor([[0.7, 0.5, 0.5]], dtype=p.dtype))
        (grad,) = torch.autograd.grad(p[0, 1], scores)
        self.assertFalse(grad[:, 2].any())
        self.assertTrue(grad[:, 0].any())
        scores2 = scores.detach().clone()
        scores2[0, 2, 1] = 1000
        self.assertTrue(
            torch.equal(train.fit.intervals(scores2, table)[:, :2], p[:, :2])
        )

    def test_objectives(self):
        x = torch.tensor(
            [
                [[0.2, 0.8], [0, 0], [0, 0]],
                [[0, 0], [0, 0.3], [0.7, 0]],
                [[0.5, 0], [0, 0.5], [0, 0]],
            ],
            dtype=torch.float64,
        )
        u, d, p = train.condition(x)
        self.assertTrue(torch.equal(d, torch.tensor([0, 0, 1], dtype=x.dtype)))
        a = torch.tensor([1, 0, 0], dtype=x.dtype)
        y = torch.tensor([1, 0, 1], dtype=x.dtype)
        loss = {k: train.objective(k, p, a, u, d, y) for k in train.MODES}
        torch.testing.assert_close(loss["weighted"], loss["detection"] * d.square())
        torch.testing.assert_close(
            loss["half"], 0.5 * (loss["weighted"] + loss["tool"])
        )
        torch.testing.assert_close(loss["tool"], (y - x[..., 1].sum(-1)).square())
