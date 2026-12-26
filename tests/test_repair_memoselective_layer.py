import unittest

import numpy as np
import rtm_repair_memoselective_layer as p
import torch
from test_repair_memocenter_layer import Curve, example


class TestSelection(unittest.TestCase):
    def test_sign(self):
        rec, _, _ = example(8)
        a = torch.randn(8, 2, 8) * 0.1

        def cross(z):
            y = p.project(Curve(), rec, "internal", p.shifts(z)[:4])
            return (y[0] - y[1] - y[2] + y[3]) / 4

        for side in range(2):
            x = a.clone()
            x[:, side] *= -1
            torch.testing.assert_close(cross(x), -cross(a))
            x[:, side] = 0
            torch.testing.assert_close(cross(x), torch.zeros(8, 2))

    def test_shape(self):
        rec, _, _ = example(8)
        f = [p.Joint(8, 10, (3, 6)) for _ in range(3)]
        args = (Curve(), rec, f, torch.randn(8, 2, 10), torch.ones(8))
        y, step, z, side = p.paths(*args)
        self.assertEqual(y.shape, (29, 8, 2))
        self.assertEqual(z.shape, (8, 2, 6))
        self.assertEqual(side.shape, (8, 2))
        torch.testing.assert_close(step[0], -step[3])
        torch.testing.assert_close(step[1], -step[2])
        torch.testing.assert_close(step[0], step[4] + step[5])
        with self.assertRaises(ValueError):
            p.paths(*args[:2], f[:1], *args[3:])

    def test_timings(self):
        rec, _, _ = example(64)
        net = p.Joint(8, 10, (3, 6))
        t = p.measure(Curve(), rec, [net] * 3, torch.randn(64, 2, 10), torch.ones(64))
        self.assertEqual(t.shape, (20, 4))
        self.assertTrue(np.all(t > 0))

    def test_each_side(self):
        z = torch.zeros((3, 2, 6))
        z[:, 0, 0] = 2
        z[:, 0, 3] = torch.tensor([1.0, 0.99, -1.3])
        z[2, 1, 1] = -1.0
        expected = torch.tensor([[False, False], [True, False], [False, True]])
        torch.testing.assert_close(p.gate(z).squeeze(-1), expected)
        torch.testing.assert_close(p.gate(-z), p.gate(z))
        with self.assertRaises(ValueError):
            p.gate(z[..., 1:])

    def test_only_relation(self):
        rec, _, _ = example(8)
        f = [p.Joint(8, 10, (3, 6)) for _ in range(3)]
        x = torch.randn(8, 2, 10)
        orientation = torch.ones(8)
        a, b, _ = f[0](rec["h"], x, orientation)
        out, steps, _, _ = p.paths(Curve(), rec, f, x, orientation)
        torch.testing.assert_close(steps, torch.stack(p.shifts(b)))
        torch.testing.assert_close(
            out[16:20], p.project(Curve(), rec, "internal", p.shifts(a + b)[:4])
        )
        torch.testing.assert_close(out[20:24], out[:4])
