"""Numerical identities, ragged report slots, clipping, and disposable routing."""

import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_model import recurrent
from rtm_repair_memodaydory_route import POLICIES, Routed, redistribute
from rtm_repair_memodaydory_routeaudit import run
from rtm_repair_memodaydory_routecheck import reference
from rtm_repair_memodaydory_routereplay import sample
from test_repair_memodaydory_compact import toy


class MassTransfer(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.t, self.m, self.s = sample()
        gen = torch.Generator().manual_seed(617)
        self.q, self.k, self.v = (
            torch.randn(4, n, 13, 5, dtype=torch.float64, generator=gen)
            for n in (6, 2, 2)
        )

    def test_reference_swap_linearity_and_padding(self):
        inputs = (self.q, self.k, self.v, self.s, self.m[:, 0])
        changes = []
        for mode in POLICIES:
            delta, mass = redistribute(*inputs, mode)
            a, b, prob = reference(*inputs, mode)
            torch.testing.assert_close(mass, prob)
            torch.testing.assert_close(a + delta, b)
            changes.append(delta)
        torch.testing.assert_close(changes[0] + changes[1], changes[2] * 2)
        torch.testing.assert_close(changes[3], torch.zeros_like(changes[3]))
        k = self.k.clone()
        k[:2, :, -1] += 1e6
        other, rev = redistribute(
            self.q, k, self.v, self.s.flip(1), self.m[:, 0], "target"
        )
        torch.testing.assert_close(other, changes[1])
        torch.testing.assert_close(rev, mass.flip(-1))

    def test_extreme_and_equal(self):
        q, k = torch.ones_like(self.q), torch.ones_like(self.k)
        k[:, :, 1:4] *= -1000
        out, p = redistribute(q, k, self.v, self.s, self.m[:, 0], "target")
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(float(p[0, :, 0].max()), 0.0)
        delta, _ = redistribute(
            q, k, torch.ones_like(self.v), self.s, self.m[:, 0], "other"
        )
        torch.testing.assert_close(delta, torch.zeros_like(delta))

    def test_reset_after_error(self):
        cfg, w, _ = toy(torch.float32)
        net = Routed(cfg, w, backend=recurrent, chunk=2)

        def once(spans):
            return net.route(self.t, self.m, spans, 4, "target")[0]

        clean = once(self.s)
        broken = self.s.clone()
        broken[0, 1, 0] = broken[1, 0, 0] = 1
        with self.assertRaises(ValueError):
            once(broken)
        self.assertIsNone(net._bank)
        self.assertIsNone(net._routing)
        self.assertIsNone(net._marks)
        torch.testing.assert_close(once(self.s), clean, rtol=0, atol=0)

    def test_no_output_block(self):
        cfg, w, _ = toy(torch.float64)
        cfg["layer_types"] = cfg["layer_types"][:6]
        cfg["n_output_layers"] = 0
        net = Routed(cfg, w)
        for direct in (False, True):
            args = (self.t, self.m, self.s, 4, "target", direct)
            a, b, c, d = net.route(*args)
            ref = run(cfg, w, *args)
            for got, want in zip((a, b, c), ref, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=1e-10)
            self.assertLessEqual(float(d[:, 4].max()), 1 + 1e-10)

    def test_causal_change_and_reverse(self):
        cfg, w, _ = toy(torch.float64)

        class Tap(Routed):
            def layer(net, x, j, cond=None):
                z = super().layer(x, j, cond)
                if j == 4:
                    net.snapshot = z.clone()
                return z

        net = Tap(cfg, w)

        def load(policy):
            score = net.route(self.t, self.m, self.s, 4, policy)[0]
            return score, net.snapshot

        _, base = load("unchanged")
        clean, fresh = load("target")
        old, stale = load("other")
        self.assertFalse(torch.equal(clean, old))
        mask = torch.arange(fresh.size(1)) < self.m[:, 0, None]
        torch.testing.assert_close(base[mask], fresh[mask], rtol=0, atol=0)
        torch.testing.assert_close(base[mask], stale[mask], rtol=0, atol=0)
        torch.testing.assert_close(load("target")[0], clean, rtol=0, atol=0)
        torch.testing.assert_close(load("other")[0], old, rtol=0, atol=0)
