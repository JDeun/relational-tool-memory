import unittest

import rtm_repair_memosymmetry_data as d
import rtm_repair_memosymmetry_layer as p
import torch
from test_repair_memocenter_layer import Curve, example


class TestRegularizer(unittest.TestCase):
    def test_alignment(self):
        value = torch.tensor([1.0, -1.0, -1.0, 1.0, -3.0, 3.0, 3.0, -3.0])
        y = torch.stack([value, -value], 1)
        self.assertAlmostEqual(p.disagreement(y).item(), 0.0)
        self.assertEqual(p.disagreement(y.abs()).item(), 0.0)
        self.assertAlmostEqual(
            p.disagreement(torch.stack([value.abs(), -value.abs()], 1)).item(),
            value.tanh().square().mean().item(),
            places=6,
        )
        with self.assertRaises(ValueError):
            p.disagreement(y[1:])

    def test_gradients(self):
        rec, _, _ = example(8)
        net = p.Joint(8, 10, (3, 6))
        x = torch.randn(8, 2, 10) * 0.04

        def loss(name):
            return p.losses(
                Curve(),
                rec,
                net,
                x,
                torch.ones(8),
                torch.arange(8) % 2,
                torch.zeros(8, 2),
                name,
            )

        a, b = loss("internal"), loss("rotate")
        torch.testing.assert_close(a[1:3], b[1:3])
        self.assertEqual(b[3].item(), 0)
        self.assertGreater(a[3].item(), 0)
        torch.testing.assert_close(a[0], b[0] + a[3])
        a[3].backward()
        self.assertGreater(net.direction.grad.abs().sum().item(), 0)

    def test_fits(self):
        rec, _, _ = example(4096)
        args = (
            Curve(),
            rec,
            torch.randn(4096, 2, 10) * 0.02,
            torch.ones(4096),
            torch.arange(4096) % 2,
            torch.rand(4096, 2).round(),
        )
        batches = torch.tensor(d.layouts()["trainBatches"])
        fits = [p.fit(*args, name, (3, 6), batches) for name in p.MODES]
        for i, (net, c) in enumerate(fits):
            self.assertEqual(c.shape, (80, 4))
            self.assertEqual(c[:, 3].sum().item() > 0, i < 3)
            torch.testing.assert_close(c[:, 1:].sum(1), c[:, 0])
            self.assertFalse(any(v.requires_grad for v in net.parameters()))
        torch.testing.assert_close(fits[0][1][0, 1:3], fits[3][1][0, 1:3])
