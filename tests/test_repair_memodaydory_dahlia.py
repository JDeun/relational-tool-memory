import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rtm_repair_memodaydory_dahlia as d
import torch


class TestDahlia(unittest.TestCase):
    def test_direction(self):
        r = torch.tensor([[[1, -2, 1], [1, 0, 0]]], dtype=torch.float64)
        self.assertEqual(d.direction(r).tolist(), [[0.25, -0.5, 0.25]])
        with self.assertRaises(ArithmeticError):
            d.direction(torch.zeros_like(r))

    def test_two_rows(self):
        p, a, b, c = d.inputs(11, 2, 2)
        self.assertEqual(p.shape, (2, 6))
        self.assertTrue((a != b).all())
        self.assertTrue(((0 < c) & (c < 1)).all())
        with self.assertRaises(ValueError):
            d.inputs(9, 1, 1)

    def test_mix(self):
        w = torch.tensor([[2, 6], [6, -2]], dtype=torch.float64)
        x = d.mix(w, [0], [1], torch.tensor([0.25], dtype=torch.float64))
        self.assertEqual(x.tolist(), [[5, 0]])

    def test_tap_order(self):
        stack = SimpleNamespace(nets=(1, 2, 3))

        def project(net, prev, x, count):
            return SimpleNamespace(state=prev + x), net, -net

        def emit(net, h, x, u, r, state, count):
            return x + net

        with patch.object(d.a.g, "project", project), patch.object(d.a.g, "emit", emit):
            taps, x, caches = d.advance(stack, (10, 20, 30), 4)
        self.assertEqual(taps, [(4, 1, -1, 14), (5, 2, -2, 25), (7, 3, -3, 37)])
        self.assertEqual(x, 10)
        self.assertEqual([v.state for v in caches], [14, 25, 37])
