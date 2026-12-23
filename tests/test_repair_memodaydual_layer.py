"""Two independently addressable channels and frozen nonlinear interaction."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydual_layer as d
import torch
from rtm_repair_memodaydual_policy import scores


class Tail:
    width = 16

    def replay(self, h, skip, aux):
        return h.tanh() + skip

    def project(self, x):
        return x[:, :8]

    def external(self, x, delta):
        return self.project(x + delta)


class DualTest(unittest.TestCase):
    def test_orientation_and_symmetry(self):
        net = d.Dual(16)
        t = torch.linspace(-0.9, 0.9, 40).reshape(5, 8)
        pair = torch.arange(10).reshape(5, 2) % 8
        u, v = net.writes(t, pair)
        a, b = net.writes(-t, pair.flip(1))
        torch.testing.assert_close(u, b, rtol=0, atol=0)
        torch.testing.assert_close(v, a, rtol=0, atol=0)
        pair[:, 1] = (pair[:, 1] + 2) % 8
        c, e = net.writes(t, pair)
        torch.testing.assert_close(c, u, rtol=0, atol=0)
        self.assertFalse(torch.equal(e, v))
        self.assertEqual(sum(p.numel() for p in net.parameters()), 24 * 16)
        with self.assertRaises(ValueError):
            d.Dual(15)
        with self.assertRaises(ValueError):
            net.writes(t[:2], pair)

    def test_paths_and_correction(self):
        h = torch.randn(128, 16, generator=torch.Generator().manual_seed(134))
        rec = {"h": h, "skip": h, "aux": h, "final": h.tanh() + h}
        pair = torch.arange(32)[:, None].add(torch.tensor([0, 1])) % 8
        bad = pair.clone()
        bad[:, 1] = (bad[:, 1] + 3) % 8
        y = pair[:, torch.arange(128) % 2].T
        with patch.object(d.scalar, "STEPS", 3), torch.no_grad():
            for path in d.PATHS:
                net, loss = d.fit(13, path, Tail(), rec, h, pair, y)
                self.assertTrue(torch.isfinite(loss).all())
                direction = net.direction(h)
                result = d.predict(
                    net,
                    Tail(),
                    rec,
                    direction,
                    pair,
                    path,
                    (bad, pair) if path == "internal" else None,
                )
                self.assertEqual(result["main"].shape, (128, 32, 8))
                if path == "internal":
                    self.assertTrue(torch.equal(result["main"], result["restored"]))
                    self.assertTrue((result["restoredNorm"] == 0).all())
                    self.assertTrue((result["wrongNorm"] > 0).all())
                    with self.assertRaises(AssertionError):
                        d.predict(net, Tail(), rec, direction, pair, path, (bad, bad))

    def test_additive_removes_one_baseline(self):
        h = np.ones((3, 256, 32, 8), dtype=np.float32)
        raw = {
            "dual_logits": np.stack([h, 2 * h, 3 * h], axis=1),
            "dual_noEpisode": 4 * h,
            "dual_noRelation": 5 * h,
            "logits": np.stack([h] * 4, axis=1),
        }
        x = scores(raw)
        np.testing.assert_array_equal(x[0, :, 0, 0, 0], [1, 2, 3, 4, 5, 8])
        raw["dual_noEpisode"][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            scores(raw)
