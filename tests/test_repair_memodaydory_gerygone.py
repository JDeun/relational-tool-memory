import unittest

import rtm_repair_memodaydory_gerygone as t
import torch


class Check(unittest.TestCase):
    def test_unchanged(self):
        prior = torch.tensor([-0.5, 0.25], dtype=t.D)
        dot = prior[:, None, None].expand(2, 2, 2)
        torch.testing.assert_close(t.update(dot, prior), prior)

    def test_marginal(self):
        dot = torch.tensor([[[0.0, 2.0], [0.0, 0.0]]], dtype=t.D)
        weight = torch.tensor(2.5, dtype=t.D).cosh()
        self.assertAlmostEqual(
            t.update(dot, dot.new_zeros(1)).item(), float((weight - 1) / (weight + 1))
        )

    def test_alignment(self):
        axes = t.geometry(5101498, 30)
        frame = t.Basis(axes, t.normalize(axes.sum(0)))
        x = torch.eye(8, dtype=t.D).reshape(4, 2, 8)
        z, _, pair = t.aligned(x, frame, x.new_zeros(4))
        torch.testing.assert_close(t.g.dot(z, frame.shared), pair)
        torch.testing.assert_close(pair[:, 0], t.g.dot(x[:, 0], axes[0]))
        torch.testing.assert_close(pair[:, 1], t.g.dot(x[:, 1], axes[1]))

    def test_sparse_match(self):
        net = t.g.Dory(*t.g.fixture(5101497, rows=1, length=2)[:2])
        axes = t.geometry(5101497, 60)
        frame = t.Basis(axes, t.normalize(axes.sum(0)))
        sample, _, ans = t.world(5101499, 5, axes, True)
        self.assertTrue((ans.conflict.view(-1, 2).sum(1) == 1).all())
        z = torch.zeros(10, dtype=torch.long)
        ev = t.a.Selection(z, z, z.double(), z.double())
        args = (net, sample, frame, ev, "write", sample.x.new_ones(9))
        left = t.execute(*args)
        right = t.execute(*args, backend=t.g.expansion)
        self.assertLess(t.r.equal_run(left[0], right[0]), t.g.TOL)
