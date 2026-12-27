import unittest

import rtm_repair_memodaydory_leafbird as l
import torch


class Check(unittest.TestCase):
    def test_bounded(self):
        x = torch.tensor([[3.0, 4.0]], dtype=l.D)
        lo, hi = l.interval(x, x[:, 0], x.new_tensor(0.0))
        self.assertEqual(lo.item(), 1.0)
        self.assertAlmostEqual(hi.item(), torch.cosh(x.new_tensor(5.0)).item())

    def test_same(self):
        x = torch.ones(3, 2, 2, dtype=l.D)
        axes = torch.eye(2, dtype=l.D)
        score, where, _ = l.screen(x, axes, x.new_zeros(3))
        self.assertTrue(score.all())
        self.assertEqual(where, [3, 0, 0, 0])

    def test_direct(self):
        axes = torch.eye(2, dtype=l.D)
        frame = l.t.Basis(axes, l.t.normalize(axes.sum(0)))
        x = torch.tensor(
            [[[1.0, 2.0], [4.0, -1.0]], [[-1.0, 2.0], [0.5, 1.0]]], dtype=l.D
        )
        prior = x.new_tensor([0.0, 0.25])
        guess, stages, _ = l.screen(x, axes, prior)
        actual = l.direct(x, prior)
        self.assertEqual(sum(stages), 2)
        self.assertTrue(torch.equal(guess, actual > 0))
        dots, y = l.dependent(x, frame, prior)
        torch.testing.assert_close(dots, x)
        torch.testing.assert_close(actual, y)
