import unittest

import numpy as np
import rtm_repair_memopolar_layer as p
import torch
from test_repair_memocenter_layer import Curve, example


class TestPolar(unittest.TestCase):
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
        self.assertEqual(y.shape, (25, 8, 2))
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
