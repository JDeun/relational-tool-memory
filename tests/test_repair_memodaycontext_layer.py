"""Paired path budgets, signal removal and native intervention checks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycontext_layer as layer
import rtm_repair_memodaycontext_run as run
import torch


class Tail:
    width = 12

    def replay(self, h, skip, aux):
        return h.tanh() + skip

    def project(self, h):
        return h[:, :8]

    def external(self, h, delta):
        return self.project(h + delta)

    def live(self, x, delta):
        return delta[:, :8] + x[:, -1, None], delta.norm(dim=1)

    def live_external(self, x, delta):
        return delta[:, :8] - x[:, -1, None], delta.norm(dim=1)


class BindingTests(unittest.TestCase):
    def test_erase_and_corrupt(self):
        pair = torch.tensor([[3, 5], [2, 0]])
        slots = torch.eye(8)[pair]
        score = torch.tensor([1.0, -1.0])
        mix = layer.combine(score, slots)
        a = layer.combine(score, slots, "noEpisode")
        b = layer.combine(score, slots, "noRelation")
        torch.testing.assert_close(mix, a + b)
        torch.testing.assert_close(layer.combine(score, slots, "fixed"), slots.mean(1))
        self.assertTrue(torch.equal(mix.argmax(1), torch.tensor([3, 0])))
        bad = slots.clone()
        bad[:, 1] = torch.eye(8)[[4, 7]]
        self.assertTrue(torch.equal(b, layer.combine(score, bad, "noRelation")))
        self.assertFalse(torch.equal(mix, layer.combine(score, bad)))
        with self.assertRaises(ValueError):
            layer.combine(score, slots, "bad")

    def test_fit_and_batch(self):
        tail = Tail()
        gen = torch.Generator().manual_seed(47)
        h = torch.randn(128, tail.width, generator=gen)
        skip = h.square()
        rec = {"h": h, "skip": skip, "aux": h[:, :1], "final": h.tanh() + skip}
        pair = torch.arange(32)[:, None].add(torch.tensor([0, 1])) % 8
        y = pair[:, torch.arange(128) % 2].T
        x = layer.centered(h, h)
        counts = []
        with patch.object(layer, "STEPS", 3):
            for path in layer.PATHS:
                net, curve = layer.fit(837, path, tail, rec, x, pair, y)
                self.assertTrue(torch.isfinite(curve).all())
                counts.append(sum(p.numel() for p in net.parameters()))
                if path == "binary":
                    continue
                score = net.score(x)
                result, code = layer.predict(net, tail, rec, score, pair, path)
                self.assertEqual(result.shape, (128, 32, 8))
                self.assertTrue(
                    torch.allclose(code.sum(-1), torch.ones_like(result[..., 0]))
                )
                ids = torch.arange(0, 128, 7)
                l, _, c = layer.response(
                    net,
                    tail,
                    layer.pick(rec, ids),
                    score[ids],
                    torch.eye(8)[pair[ids % 32]],
                    path,
                )
                torch.testing.assert_close(l, result[ids, ids % 32])
                torch.testing.assert_close(c, code[ids, ids % 32])
            self.assertEqual(counts, [321, 321, 321, 225])
            with self.assertRaises(ValueError):
                layer.fit(837, "internal", tail, rec, x, pair, y[:2])

    def test_unpadded_native(self):
        x = [[i % 4] * (1 + i % 3) for i in range(120)]
        order = torch.arange(119, -1, -1)
        delta = torch.ones(120, 12)
        for external in (True, False):
            expected = delta[:, :8] + (order[:, None] % 4) * (-1 if external else 1)
            logits, _ = run.validate(Tail(), x, order, delta, expected, external)
            np.testing.assert_array_equal(logits.numpy(), expected.numpy())
            with self.assertRaises(ValueError):
                run.validate(Tail(), x, order, delta, expected + 1, external)
