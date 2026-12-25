"""Synthetic checks for endpoint-only updates after an internal Dory write."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_last_check import reference
    from rtm_repair_memodaydory_last_model import Last
    from test_repair_memodaydory_suffix_model import readers


@unittest.skipIf(torch is None, "requires torch")
class LastEndpoint(unittest.TestCase):
    def setUp(self):
        self.ids = torch.arange(28).reshape(4, 7)
        self.pos = torch.tensor([0, 6, 3, 4])
        self.gate = torch.tensor([-0.25, 0.95], dtype=torch.float64)
        self.net = self.make(47)

    def make(self, end):
        base = readers(self.gate.dtype, end)[0]
        return Last(base.c, base.w)

    def test_shifted_exit(self):
        g = self.gate
        for end in (7, 42, 43, 45, 47, 52):
            net = self.make(end)
            ctx, cold = net.capture(self.ids, self.pos, g)
            self.assertEqual(ctx.encoded is None, end <= 42)
            self.assertEqual(
                set(ctx.prefix), {"model.layers.46.mixer.", "model.layers.51.mixer."}
            )
            self.assertEqual(
                ctx.retained(), sum(t.numel() * t.element_size() for t in ctx.tensors())
            )
            replay = net.replay(ctx, g)
            for gate in (-g, g * 0, g):
                truth = reference(net.c, net.w, self.ids, self.pos, gate)
                actual = net.replay(ctx, gate)
                torch.testing.assert_close(actual, truth, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(replay, actual, atol=0, rtol=0)
            torch.testing.assert_close(cold, truth, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(
                net.base(self.ids, self.pos),
                net.full(self.ids, self.pos, g * 0)[-1],
                atol=0,
                rtol=0,
            )
            self.assertIsNone(net._job)

    def test_mutation(self):
        net = self.net
        ctx, cold = net.capture(self.ids, self.pos, self.gate)
        saved = net.replay(ctx, self.gate)
        self.ids.zero_()
        self.pos.zero_()
        cold[0].zero_()
        changed = net.replay(ctx, self.gate)
        torch.testing.assert_close(saved, changed, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            self.make(47).replay(ctx, self.gate)
        ctx.prefix["model.layers.51.mixer."][0].add_(1)
        with self.assertRaises(ValueError):
            net.replay(ctx, self.gate)
        ctx, _ = net.capture(self.ids, self.pos, self.gate)
        net.w["model.norm_f.weight"].mul_(0.99)
        with self.assertRaises(ValueError):
            net.replay(ctx, self.gate)
        ctx, _ = net.capture(self.ids, self.pos, self.gate)
        net.c["rms_norm_eps"] = 0.2
        with self.assertRaises(ValueError):
            net.replay(ctx, self.gate)

    def test_cache_excludes_old_edits(self):
        net = self.net
        a, _ = net.capture(self.ids, self.pos, self.gate)
        b, _ = net.capture(self.ids, self.pos, -self.gate)
        torch.testing.assert_close(
            tuple(a.tensors()), tuple(b.tensors()), rtol=0, atol=0
        )
        g = self.gate.clone()
        g[0] = 0
        for x, y in zip(net.replay(a, g), net.replay(a, self.gate), strict=True):
            self.assertTrue(torch.equal(x[2:], y[2:]))

    def test_errors(self):
        net = self.net
        with (
            patch.object(net, "_margin", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            net.capture(self.ids, self.pos, self.gate)
        self.assertIsNone(net._job)
        ctx, _ = net.capture(self.ids, self.pos, self.gate)
        for g in (
            self.gate * float("nan"),
            self.gate * 2,
            self.gate[:1],
            self.gate.float(),
        ):
            with self.assertRaises(ValueError):
                net.replay(ctx, g)
            with self.assertRaises(ValueError):
                net.capture(self.ids, self.pos, g)
        for ids, pos in (
            (self.ids, -self.pos),
            (self.ids + 32, self.pos),
            (self.ids[:3], self.pos[:3]),
            (self.ids, self.pos + 1),
        ):
            with self.assertRaises(ValueError):
                net.capture(ids, pos, self.gate)
        self.assertIsNone(net._job)
