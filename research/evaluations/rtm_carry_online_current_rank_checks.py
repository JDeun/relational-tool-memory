"""R2405. Small checks for delayed retrieval and the packed soft ranking loss."""

import unittest

import numpy as np
import rtm_carry_online_current_rank_fit as train
import torch

data = train.data
STEPS = np.array([1, 4, 7, 10, 20, 30, 40, 50])


class Retrieval(unittest.TestCase):
    def test_delay(self):
        base = np.zeros((1, 64))
        got = data.delayed_gain(base, np.ones((1, 8, 64)), np.ones(64), STEPS)
        np.testing.assert_array_equal(got[0], 64 - STEPS[data.T] - 2)

    def test_inputs(self):
        x = np.zeros((1, 1, 8, 2, 8))
        x[0, 0, :, 0, 4] = np.arange(8) / 10
        x[0, 0, :, 1, 1:4] = np.arange(8)[:, None] / 10 + np.array([0.01, 0.02, 0.03])
        grid = np.zeros((1, 1, 4, 4, 4))
        grid[0, 0, 1, 1, 0] = 0.35
        grid[0, 0, 2, 1] = [0.6, 0.8, 0.2, 0]
        live, old, e = data.inputs(x, grid, STEPS[None])
        np.testing.assert_array_equal(live[..., 0, :], old[..., 0, :])
        self.assertEqual(live[0, 0, 4, 0, 4], 0.1)
        np.testing.assert_allclose(
            live[0, 0, 4, 1], [1, 3 / 63, 0.35, 0.6, -0.6, 0.22, 0.23, 0.21]
        )
        x[:, :, 3:] = 0.9
        grid[:, :, 3] = 0.9
        for a, b in zip((live, old, e), data.inputs(x, grid, STEPS[None]), strict=True):
            np.testing.assert_array_equal(a[:, :, :6], b[:, :, :6])

    def test_objective(self):
        rng = torch.Generator().manual_seed(2405)
        e, r, s = torch.rand(3, 2, 10, dtype=torch.float64, generator=rng)
        s = s.requires_grad_()
        z = train.logits(e, s)
        a = train.expected(z, r)
        b = 0
        for t in (1, 2, 3):
            mask = torch.tensor(data.T == t)
            p = torch.softmax((2 * z).masked_fill(~mask, -torch.inf), -1)
            b = b + (p * r).sum(-1) / 3
        torch.testing.assert_close(a, b)
        g = torch.autograd.grad(a.sum(), s, retain_graph=True)[0]
        torch.testing.assert_close(g, torch.autograd.grad(b.sum(), s)[0])
        self.assertEqual(g[:, 0].abs().max().item(), 0)
        common = torch.tensor(data.T, dtype=e.dtype)
        torch.testing.assert_close(
            train.expected(train.logits(e, common), r),
            train.expected(train.logits(e, 0 * common), r),
        )

    def test_tie_and_future(self):
        a = np.array([[0.2, 0.2, 0.2, 0.9]])
        for t in range(4):
            self.assertEqual(train.previous.latest_max(a, np.array([t])).item(), t)


if __name__ == "__main__":
    unittest.main()
