import unittest

import rtm_repair_memoaux_layer as p
import torch
from test_repair_memocenter_layer import Curve, example


class Auxiliary(unittest.TestCase):
    def setUp(self):
        self.rec, _, _ = example()
        self.x = torch.randn(7, 2, 10) * 0.01
        self.orientation = torch.ones(7)
        self.net = p.old.Join(8, 10, 5)

    def test_sign(self):
        x = torch.tensor([[[4.0, 0.0, 1.0, -2.0], [5.0, 0.0, 0.5, 0.5]]])
        torch.testing.assert_close(p.side_logits(x), torch.tensor([[-16.0, 16.0]]))

    def test_controls(self):
        y = torch.arange(7) % 2
        first = torch.ones(7, 2)

        def loss(name):
            return p.losses(
                Curve(), self.rec, self.net, self.x, self.orientation, y, first, name
            )

        a = loss("internal")
        b = loss("noaux")
        torch.testing.assert_close(a[0], a[1] + a[2])
        torch.testing.assert_close(b[0], a[1])
        torch.testing.assert_close(a[1:], b[1:])
        a[2].backward()
        self.assertGreater(self.net.metric.weight.grad.abs().sum().item(), 0.0)

    def test_blind(self):
        def evaluate(x, s):
            return p.paths(Curve(), self.rec, [self.net] * 4, x, s)

        out, _, _, left = evaluate(self.x, self.orientation)
        x = self.x.clone()
        x[:, 1] *= -1
        alt, _, _, right = evaluate(x, -self.orientation)
        torch.testing.assert_close(out[0], out[-1])
        torch.testing.assert_close(out, alt)
        torch.testing.assert_close(left[..., 0], right[..., 0])
        torch.testing.assert_close(left[..., 1], -right[..., 1])
        torch.testing.assert_close(left, evaluate(self.x, -self.orientation)[3])

    def test_fit(self):
        rec, _, _ = example(1024)
        y = torch.arange(1024) % 2
        x = torch.randn(1024, 2, 10) * 0.02
        side = torch.rand(1024, 2).round()
        n = []
        for name in p.MODES:
            model, curve = p.fit(Curve(), rec, x, torch.ones(1024), y, side, name, 5)
            n.append(sum(v.numel() for v in model.parameters()))
            self.assertEqual(curve.shape, (80, 3))
            self.assertFalse(any(v.requires_grad for v in model.parameters()))
        self.assertEqual(len(set(n)), 1)
