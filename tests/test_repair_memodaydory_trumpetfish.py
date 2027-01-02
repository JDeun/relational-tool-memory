import unittest

import rtm_repair_memodaydory_trumpetfish as t
import torch

f = t.f


class Reads(unittest.TestCase):
    def test_invert(self):
        stack = f.o.t.make(4204001)
        g = f.rng(4204002)
        x = f.rand(g, 7, 8)
        _, taps, features = t.live(stack, f.prefix(stack, len(x)), x, x * 0)
        for name in t.ARMS:
            col = f.rand(g, *features[name].shape)
            y, _, ok = t.read(taps, col, name)
            self.assertTrue(ok.all())
            self.assertLess(float((y - f.dot(col, features[name])).abs().max()), 1e-7)

    def test_zero(self):
        stack = f.o.t.make(4204003)
        x = torch.ones(2, 8, dtype=t.D)
        _, taps, features = t.live(stack, f.prefix(stack, len(x)), x, x * 0)
        for name in t.ARMS:
            y, _, ok = t.read(taps, features[name] * 0, name)
            self.assertTrue(ok.all())
            self.assertEqual(float(y.abs().max()), 0.0)

    def test_small(self):
        out = t.trial(f.plan(4204011, 1)[0], 12, 32, 12)
        self.assertIn(out["slots"], [18, 72])
        self.assertEqual(out["arms"]["direct"]["diff"], 0)
