import unittest

import rtm_repair_memodaydory_gantry as g
import torch


class TestGantry(unittest.TestCase):
    def test_single(self):
        p = torch.tensor(
            [[[0.2, 0.8], [0.6, 0.4]], [[1, 0], [0, 1]]], dtype=torch.double
        )
        x = g.project(p)
        torch.testing.assert_close(
            x[0], torch.tensor([[0.4, 0.6], [0.4, 0.6]], dtype=torch.double)
        )
        self.assertTrue(torch.equal(x[1], p[1]))

    def test_joint(self):
        a, _, _, _ = g.faces()
        p = torch.tensor(
            [[0, 0, 0, 1], [0.4, 0.2, 0.1, 0.3], [0.5, 0.5, 0, 0]], dtype=torch.double
        )
        x = (p @ a.T).view(-1, 4, 4)
        torch.testing.assert_close(x[0], torch.eye(4, dtype=torch.double))
        torch.testing.assert_close(g.project(x), x, atol=1e-11, rtol=0)

    def test_normal_cone(self):
        # KKT: v - P(v) has nonpositive dot product with every vertex minus P(v).
        a, _, _, _ = g.faces()
        y = (
            torch.arange(80, dtype=torch.double)
            .cos()
            .reshape(-1, 4, 4)
            .mul(6)
            .softmax(2)
        )
        z = g.project(y)
        self.assertTrue((z >= 0).all())
        torch.testing.assert_close(z.sum(2), torch.ones_like(y[:, :, 0]))
        r = (y - z).flatten(1)
        self.assertLessEqual(
            float((r @ a - (r * z.flatten(1)).sum(1, keepdim=True)).max()), 1e-10
        )

    def test_gradient(self):
        x = (
            torch.arange(16, dtype=torch.double)
            .sin()
            .view(4, 4)
            .softmax(1)
            .requires_grad_()
        )
        direction = torch.arange(16, dtype=torch.double).cos().view(4, 4)
        y = direction - direction.mean(1, keepdim=True)
        grad = torch.autograd.grad(g.penalty(x), x)[0]
        eps = 1e-6
        centered = (
            g.penalty(x.detach() + eps * y) - g.penalty(x.detach() - eps * y)
        ) / (2 * eps)
        self.assertAlmostEqual(float((grad * y).sum()), float(centered), places=7)
