import unittest

import rtm_repair_memodaydory_calcium as c
import torch


class Calcium(unittest.TestCase):
    def test_index(self):
        s = torch.tensor(c.GRID)
        y = torch.arange(256).reshape(64, 4)
        n, v = c.collapse(s, y)
        self.assertEqual(n.tolist(), [1] * 64)
        self.assertTrue(torch.equal(y, v))

    def test_sample(self):
        n, v = c.sample(299, 123)
        self.assertEqual(int(n.sum()), 123)
        self.assertTrue(bool((v.abs() <= n[:, None]).all()))
        self.assertTrue(torch.equal(c.sample(299, 123)[1], v))

    def test_mse(self):
        n = torch.tensor([4])
        v = torch.tensor([[2] * 4])
        y = torch.tensor([[0.5] * 4])
        self.assertEqual(float(c.mse(y, n, v)), 0.75)

    def test_ols(self):
        x = c.m.features(c.GRID)
        v = x[:, [0, 1, 2, 3]]
        w = c.least_squares(x, torch.ones(64), v)
        torch.testing.assert_close(c.add_bias(x) @ w.view(7, 4), v)

    def test_gradient(self):
        x = c.m.features([(1, 1, -1)])
        stack = c.t.make(22)
        base = c.t.baseline(stack)
        for k in c.DIM:
            w = c.initialize(2, k).requires_grad_()
            c.predict(stack, base, x, w, k).sum().backward()
            self.assertGreater(w.grad[:-1].abs().max().item(), 0)
