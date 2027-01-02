"""Synthetic CPU checks of the two-layer front and ordered span pooling."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_model import Dory
    from rtm_repair_memodaydory_site_model import Sites
    from rtm_repair_memodaydory_sprout_model import Sprout, pool


@unittest.skipIf(torch is None, "requires torch")
class SproutTests(unittest.TestCase):
    def clean(self, net):
        self.assertFalse(net._active)
        for key in (
            "_ids",
            "_marks",
            "_encoded",
            "_snapshot",
            "_shared",
            "prefix",
            "gather",
            "expand",
            "_restore",
            "_pad",
        ):
            self.assertIsNone(getattr(net, key), key)

    def test_front_matches_full_capture_and_independent_pair_runs(self):
        class Tracked(Sprout):
            def layer(self, x, j, cond=None):
                self.calls.append((j, tuple(x.shape[:2]), cond))
                return super().layer(x, j, cond)

        for dtype, seed, tol in (
            (torch.float32, 812601, 2e-5),
            (torch.float64, 812602, 1e-12),
        ):
            cfg, w, ids, loc, _ = fixture(dtype, seed)
            ids = torch.nn.functional.pad(ids, (0, 4))
            all_ids, marks = ids.clone(), loc.clone()
            with patch.object(core, "YN", (1, 2)):
                _, ref = Sites(cfg, w).sites(ids, loc, (0, 1))
            net = Tracked(cfg, w)
            net.calls = []
            result = net.front(ids, loc)
            self.assertEqual(
                net.calls, [(j, (8, int(loc[:, 0].max()) + 1), None) for j in range(2)]
            )
            expected = w["model.embed_tokens.weight"][ids[torch.arange(8), loc[:, 0]]]
            for actual, correct in zip(result, (expected, ref[0], ref[1]), strict=True):
                self.assertTrue(torch.equal(actual, correct))
                self.assertFalse(actual.requires_grad)
            self.clean(net)
            parts = []
            for i in range(0, 8, 2):
                net.calls = []
                rows = slice(i, i + 2)
                parts.append(net.front(ids[rows], loc[rows]))
                self.assertEqual(
                    net.calls,
                    [(j, (2, int(loc[rows, 0].max()) + 1), None) for j in range(2)],
                )
                self.clean(net)
            for k in range(3):
                torch.testing.assert_close(
                    torch.cat([x[k] for x in parts]), result[k], atol=tol, rtol=tol
                )
            self.assertTrue(torch.equal(ids, all_ids) and torch.equal(loc, marks))

    def test_signed_write_duplicate_rows_and_dense_reference(self):
        cfg, w, ids, loc, _ = fixture(torch.float64, 812603)
        ids = ids[:1].repeat(2, 1)
        loc = loc[:1].repeat(2, 1)
        weight = w["model.embed_tokens.weight"]
        weight[ids[0, loc[0, 0]], 0] = -0.0
        originals = tuple(t.clone() for t in (ids, loc, weight))
        delta = torch.zeros(2, 8, dtype=weight.dtype)
        delta[1, 1:] = 0.04
        net = Sprout(cfg, w)
        base = net.front(ids, loc)
        x = weight[ids]
        pos = torch.arange(2), loc[:, 0]
        x[pos] = torch.where(delta != 0, x[pos] + delta, x[pos])
        dense = Dory(cfg, w)
        h0 = dense.layer(x, 0)
        h1 = dense.layer(h0, 1)

        def see(t, j, cond=None):
            if j == 0:
                self.assertTrue(torch.equal(t.view(torch.uint8), x.view(torch.uint8)))
            return invoke(t, j, cond)

        invoke = net.layer
        with patch.object(net, "layer", side_effect=see):
            result = net.front(ids, loc, delta)
        self.assertTrue(torch.equal(result[0], base[0]))
        self.assertTrue((torch.signbit(result[0][:, 0])).all())
        for k, ref in ((1, h0[pos]), (2, h1[pos])):
            self.assertTrue(torch.equal(result[k][0], base[k][0]))
            self.assertFalse(torch.equal(result[k][1], base[k][1]))
            torch.testing.assert_close(result[k], ref, rtol=1e-12, atol=1e-12)
        for t in result:
            t.fill_(float("nan"))
        for actual, old in zip((ids, loc, weight), originals, strict=True):
            self.assertTrue(
                torch.equal(actual.view(torch.uint8), old.view(torch.uint8))
            )
        torch.testing.assert_close(net.front(ids, loc), base, rtol=0, atol=0)
        self.clean(net)

    def test_span_boundaries_weight_order_and_padding(self):
        for dtype in (torch.float32, torch.float64):
            weight = torch.arange(14, dtype=dtype).reshape(7, 2)
            weight[0] = float("nan")
            ids = torch.tensor([[1, 2, 3, 4, 5, 0], [6, 1, 0, 0, 0, 0]])
            loc = torch.tensor([[4, 1, 1], [1, 0, 0]])
            r, q = pool(weight, ids, loc)
            self.assertEqual(r.dtype, torch.float64)
            self.assertEqual(q.dtype, torch.float64)
            w = weight.double()
            self.assertTrue(torch.equal(r[0], (w[1] + 2 * w[2]) / 3))
            self.assertTrue(torch.equal(q[0], (w[3] + 2 * w[4] + 3 * w[5]) / 6))
            self.assertTrue(torch.equal(r[1], w[6]) and torch.equal(q[1], w[1]))
            switched = ids.clone()
            switched[0, :2] = ids[0, :2].flip(0)
            a, b = pool(weight, switched, loc)
            self.assertFalse(torch.equal(a, r))
            self.assertTrue(torch.equal(b, q))
            expanded = pool(weight, ids.repeat(4, 1), loc.repeat(4, 1))
            torch.testing.assert_close(
                expanded, (r.repeat(4, 1), q.repeat(4, 1)), atol=0, rtol=0
            )

    def test_invalid_inputs_nested_calls_and_cleanup(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 812604)
        table = w["model.embed_tokens.weight"]
        net = Sprout(cfg, w)
        badmarks = loc.clone()
        badmarks[0, 2] += 1
        padded = ids.clone()
        padded[-1, -1] = 1
        for tokens, marks in (
            (ids[:4], loc[:4]),
            (ids.int(), loc),
            (ids, loc.float()),
            (ids, badmarks),
            (padded, loc),
            (ids, loc * 0),
            (ids, loc - 100),
            (ids + len(table), loc),
            (ids.to_sparse(), loc),
        ):
            with self.assertRaises(ValueError):
                net.front(tokens, marks)
            with self.assertRaises(ValueError):
                pool(table, tokens, marks)
            self.clean(net)
        for delta in (
            1,
            torch.zeros(2, 8),
            torch.zeros(8, 8, dtype=torch.float64),
            torch.full((8, 8), float("inf")),
        ):
            with self.assertRaises(ValueError):
                net.front(ids, loc, delta)
            self.clean(net)
        with (
            patch.object(net, "layer", side_effect=lambda x, j: net.front(ids, loc)),
            self.assertRaisesRegex(RuntimeError, "Overlapping"),
        ):
            net.front(ids, loc)
        self.clean(net)
        self.assertTrue(torch.isfinite(net.front(ids, loc)[1]).all())
        self.clean(net)
