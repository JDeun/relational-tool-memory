"""Synthetic CPU capsule checks against full and independent dense forwards."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_capsule_model import Capsule
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_model import Dory
    from rtm_repair_memodaydory_row_model import PackedLast
    from rtm_repair_memodaydory_site_model import Sites


def shift(h):
    return h.roll(1, dims=1) * 0.02


def dense(cfg, w, ids, loc):
    rows = torch.arange(8)
    trace = {}

    class Reference(Dory):
        def layer(self, x, j, cond=None):
            out = super().layer(x, j, cond)
            trace[j] = out[rows, loc[:, 0] if j < 14 else 1]
            return out

    net = Reference(cfg, w)
    state = net.encode(ids)
    report = state[rows, loc[:, 1]]
    last = trace[13] + shift(trace[13])
    compact = torch.stack((report, last), dim=1)
    final = net.finish(compact, 1)
    margin = final[:, 1] @ (w["lm_head.weight"][1] - w["lm_head.weight"][2])
    return trace, margin


@unittest.skipIf(torch is None, "requires torch")
class CapsuleTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))

    def clean(self, net):
        self.assertFalse(net._active or net._capsule_next)
        for key in (
            "_capsule_request",
            "_ids",
            "_marks",
            "_snapshot",
            "_encoded",
            "gather",
            "expand",
            "_restore",
            "_pad",
            "_shared",
            "prefix",
            "_recall_trace",
            "_recall_request",
        ):
            self.assertIsNone(getattr(net, key), key)

    def test_pair_matches_dense_and_uses_unshared_retained_positions(self):
        class Tracked(Capsule):
            def layer(self, x, j, cond=None):
                self.calls.append((j, tuple(x.shape), cond is not None, self.n_unique))
                if j == 14:
                    self.maps = (
                        self._marks,
                        self.expand,
                        self._restore,
                        self.gather,
                        self._pad,
                    )
                return super().layer(x, j, cond)

        for dtype, seed, tol in (
            (torch.float32, 810401, 2e-5),
            (torch.float64, 810402, 1e-12),
        ):
            cfg, w, ids, loc, _ = fixture(dtype, seed)
            # Make the retained token IDs identical despite different histories.
            ids[torch.arange(8), loc[:, 1]] = 17
            ids[torch.arange(8), loc[:, 0]] = 19
            original = (ids.clone(), loc.clone())
            trace, expected = dense(cfg, w, ids, loc)
            net = Tracked(cfg, w)
            net.calls = []
            seen = []
            wrote = []

            def observe(j, h, seen=seen):
                seen.append((j, h.clone()))
                h.fill_(float("nan"))

            def write(h, wrote=wrote):
                wrote.append(h.clone())
                step = shift(h)
                h.zero_()
                return step

            got = net.capsule(ids, loc, write, "pair", observe)
            self.assertEqual([j for j, _ in seen], list(range(52)))
            self.assertEqual(len(wrote), 1)
            self.assertTrue(torch.equal(wrote[0], seen[13][1]))
            for j, h in seen:
                self.assertEqual(h.shape, (8, 8))
                torch.testing.assert_close(h, trace[j], atol=tol, rtol=tol)
            torch.testing.assert_close(got, expected, atol=tol, rtol=tol)
            self.assertEqual([c[0] for c in net.calls], list(range(52)))
            for j, shape, conditioned, count in net.calls:
                self.assertEqual(conditioned, j >= 14)
                self.assertEqual(
                    shape, (8, 8) if j == 51 else (8, 2 if j >= 14 else ids.shape[1], 8)
                )
                if j >= 14:
                    self.assertEqual(count, 16)
            self.assertLess(net.calls[0][3], int((loc[:, 0] + 1).sum()))
            marks, expand, restore, gather, pad = net.maps
            self.assertEqual(marks.tolist(), [[1, 0, 0]] * 8)
            self.assertEqual(pad.numel(), 0)
            for x in (expand.flatten(), restore, gather):
                self.assertTrue(torch.equal(x, torch.arange(16)))
            self.assertTrue(
                torch.equal(ids, original[0]) and torch.equal(loc, original[1])
            )
            self.clean(net)

    def test_full_equivalence_erasure_and_reuse(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 810403)
        net = Capsule(cfg, w)
        ordinary = PackedLast(cfg, w).recall(ids, loc, None, "base")[0]
        reference, trace = Sites(cfg, w).sites(ids, loc, (13,), lambda j, h: shift(h))
        self.assertTrue(torch.equal(net.capsule(ids, loc, None, "full"), ordinary))
        self.assertTrue(torch.equal(net.capsule(ids, loc, shift, "full"), reference))
        full = []
        pair = []
        for mode, store in (("full", full), ("pair", pair)):

            def observe(j, h, store=store):
                store.append(h)

            first = net.capsule(ids, loc, shift, mode, observe)
            blank = net.capsule(ids, loc, None, mode)
            self.assertFalse(torch.equal(first, blank))
            self.assertTrue(
                torch.equal(blank, net.capsule(ids, loc, lambda h: h.zero_(), mode))
            )
            self.assertTrue(torch.equal(first, net.capsule(ids, loc, shift, mode)))
            self.clean(net)
        self.assertTrue(torch.equal(trace[13], pair[13]))
        self.assertTrue(all(torch.equal(full[j], pair[j]) for j in range(14)))
        self.assertFalse(torch.equal(full[14], pair[14]))
        self.assertTrue(torch.equal(ordinary, net.recall(ids, loc, None, "base")[0]))

    def test_invalid_calls_cleanup_and_fresh_forward(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 810404)
        net = Capsule(cfg, w)

        def nested(h):
            return net.capsule(ids, loc, None, "pair")

        def fail(j, h):
            if j == 30:
                raise RuntimeError("Synthetic observation failure")

        for writer, mode, observer in (
            (False, "pair", None),
            (None, "other", None),
            (None, "full", True),
            (lambda h: h[0], "pair", None),
            (lambda h: h.double(), "full", None),
            (lambda h: h.fill_(float("inf")), "pair", None),
        ):
            with self.assertRaises(ValueError):
                net.capsule(ids, loc, writer, mode, observer)
            self.clean(net)
        for writer, observer in ((nested, None), (None, fail)):
            with self.assertRaises(RuntimeError):
                net.capsule(ids, loc, writer, "pair", observer)
            self.clean(net)
        bad = loc.clone()
        bad[0, 2] += 1
        for tokens, offsets in ((ids.int(), loc), (ids[:6], loc[:6]), (ids, bad)):
            with self.assertRaises(ValueError):
                net.capsule(tokens, offsets, None, "pair")
            self.clean(net)
        got = net.capsule(ids, loc, None, "pair")
        self.assertTrue(
            torch.equal(got, Capsule(cfg, w).capsule(ids, loc, None, "pair"))
        )
        self.clean(net)
