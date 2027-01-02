"""Parity must hold without committing both destinations to opposite actions."""

import unittest

import rtm_repair_memodayboth_layer as layer
import torch


class LayerTest(unittest.TestCase):
    def setUp(self):
        self.t = torch.randn(
            2, 256, 8, dtype=torch.double, generator=torch.Generator().manual_seed(48)
        )
        self.y = torch.tensor([1, 1, 1, -1, -1, 1, -1, -1] * 32)
        self.w = layer.fit(self.t, self.y)

    def test_exchange(self):
        a = {"h": self.t[0, ::2], "final": self.t[1, ::2]}
        b = {"h": self.t[0, 1::2], "final": self.t[1, 1::2]}
        u, v = layer.scores(self.w, a, b)
        x, y = layer.scores(self.w, b, a)
        torch.testing.assert_close(u, x)
        torch.testing.assert_close(v, -y)
        torch.testing.assert_close((u + v + x + y) / 2, u)
        self.assertTrue((u.abs() > 1e-3).any())
        self.assertTrue((v.abs() > 1e-3).any())

    def test_common_only(self):
        w = layer.fit(self.t, torch.ones_like(self.y))
        torch.testing.assert_close(w["weights"], torch.zeros_like(w["weights"]))
        self.assertEqual(w["offsets"][:, 0].tolist(), [1.0, 0.0, 1.0])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            layer.fit(self.t, self.y * 0)
        with self.assertRaises(ValueError):
            layer.fit(self.t[:, :128], self.y)

    def test_zero(self):
        z = torch.zeros_like(self.t)
        w = layer.fit(z, self.y)
        self.assertFalse(w["weights"].any())
        self.assertFalse(w["offsets"].any())
