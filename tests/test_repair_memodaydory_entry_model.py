"""Use unrelated synthetic weights and ID rows for pre-loop cutoff checks."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_entry_model import Entry
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_seam_model import Remat
    from rtm_repair_memodaydory_site_model import Sites


@unittest.skipIf(torch is None, "requires torch")
class EntryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))

    def clean(self, net):
        self.assertFalse(net._active or net._source_seen)
        for name in (
            "_ids",
            "_marks",
            "_encoded",
            "_cut_request",
            "_recall_request",
            "_recall_trace",
            "gather",
            "expand",
            "_shared",
            "_snapshot",
            "_restore",
            "_pad",
        ):
            self.assertIsNone(getattr(net, name), name)

    def test_skip_and_agreement_against_full(self):
        class Tracked(Entry):
            def layer(self, x, j, cond=None):
                self.visits.append((j, len(x), cond is not None))
                if j == self._cut_request[1] + 1:
                    self.next_map = self.expand.clone()
                return super().layer(x, j, cond)

        for dtype, seed, eps in (
            (torch.float32, 726301, 2e-5),
            (torch.float64, 726302, 1e-12),
        ):
            cfg, w, ids, loc, heads = fixture(dtype, seed)
            ids[5], loc[5] = ids[3], loc[3]
            full = Sites(cfg, w)
            net = Tracked(cfg, w)

            def shift(h, heads=heads):
                return 0.025 * h.norm(dim=1, keepdim=True) * heads[2]

            for source, stop, rows in (
                (0, 1, [1]),
                (5, 11, []),
                (5, 11, [3, 5]),
                (5, 11, [0, 1, 3, 4, 7]),
                (5, 13, [1]),
                (5, 13, [0, 2, 3, 6, 7]),
                (5, 13, list(range(8))),
                (12, 13, []),
            ):
                with self.subTest(dtype=dtype, source=source, stop=stop, rows=rows):
                    before = (ids.clone(), loc.clone())
                    mask = torch.tensor([i in rows for i in range(8)])
                    expected, trace = full.sites(
                        ids,
                        loc,
                        (source, stop),
                        lambda j, h, s=source, fn=shift: fn(h) if j == s else None,
                    )
                    calls = []

                    def write(j, h, fn=shift, calls=calls):
                        calls.append((j, h.clone()))
                        delta = fn(h)
                        h.zero_()
                        return delta

                    def select(j, h, mask=mask, calls=calls):
                        calls.append((j, h.clone()))
                        h.fill_(float("nan"))
                        return mask

                    net.visits = []
                    keep, margin = net.cut(ids, loc, source, stop, write, select)
                    self.assertEqual([j for j, _ in calls], [source, stop])
                    for j, h in calls:
                        self.assertTrue(torch.equal(h, trace[j]))
                    self.assertEqual(keep.tolist(), rows)
                    self.assertEqual(keep.dtype, torch.long)
                    self.assertTrue(torch.equal(margin > 0, expected[keep] > 0))
                    tol = 0 if len(rows) == 8 else eps
                    torch.testing.assert_close(
                        margin, expected[keep], rtol=tol, atol=tol
                    )
                    self.assertEqual(
                        net.visits,
                        [
                            (j, 8 if j <= stop else len(rows), j >= 14)
                            for j in range(52)
                            if j <= stop or rows
                        ],
                    )
                    if rows == [3, 5]:
                        n = int(loc[3, 0]) + 1
                        self.assertEqual(net.next_map[:, :n].unique().numel(), 2 * n)
                    self.assertTrue(
                        torch.equal(ids, before[0]) and torch.equal(loc, before[1])
                    )
                    self.clean(net)

    def test_no_recurrent_or_remaining_input_for_empty(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 726303)
        net = Entry(cfg, w)
        with (
            patch.object(net, "conditions", side_effect=AssertionError),
            patch.object(core, "margin", side_effect=AssertionError),
        ):
            keep, margin = net.cut(
                ids, loc, 5, 11, None, lambda j, h: torch.zeros(8, dtype=torch.bool)
            )
            self.assertEqual((keep.shape, margin.shape), ((0,), (0,)))
            self.assertEqual(net.n_unique, 0)
        self.clean(net)

    def test_downstream_and_ordinary_suffix(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 726304)
        net = Entry(cfg, w)
        old = Remat(cfg, w)
        mask = torch.arange(8) % 2 == 1
        for src, exit_layer in ((5, 14), (20, 37), (42, 49)):
            args = ids, loc, src, exit_layer, None, lambda j, h: mask
            torch.testing.assert_close(net.cut(*args), old.cut(*args), atol=0, rtol=0)
            self.clean(net)
        args = ids, loc, None, "base", lambda h: mask
        torch.testing.assert_close(net.suffix(*args), old.suffix(*args), atol=0, rtol=0)

    def test_rejections_cleanup_reentry_and_reuse(self):
        cfg, w, ids, loc, _ = fixture(torch.float64, 726305)
        net = Entry(cfg, w)

        def all_rows(j, h):
            return torch.ones(8, dtype=torch.bool)

        def nested(j, h):
            return net.cut(ids, loc, 5, 11, None, all_rows)

        for source, exit_layer in (
            (-1, 11),
            (0, 0),
            (True, 11),
            (5, 5),
            (11, 5),
            (5, 13.0),
            (1, False),
        ):
            with self.assertRaises(ValueError):
                net.cut(ids, loc, source, exit_layer, None, all_rows)
            self.clean(net)
        for write, select in (
            (lambda j, h: h.float(), all_rows),
            (lambda j, h: h.fill_(float("inf")), all_rows),
            (None, lambda j, h: torch.ones(8)),
            (None, lambda j, h: torch.ones(2, dtype=torch.bool)),
        ):
            with self.assertRaises(ValueError):
                net.cut(ids, loc, 5, 13, write, select)
            self.clean(net)
        for write, select in ((nested, all_rows), (None, nested)):
            with self.assertRaisesRegex(RuntimeError, "Overlapping"):
                net.cut(ids, loc, 5, 11, write, select)
            self.clean(net)
        bad = loc.clone()
        bad[1, 2] += 1
        with self.assertRaises(ValueError):
            net.cut(ids, bad, 5, 11, None, all_rows)
        self.clean(net)
        keep, got = net.cut(ids, loc, 5, 11, None, all_rows)
        self.assertEqual(keep.tolist(), list(range(8)))
        self.assertTrue(torch.equal(got, Sites(cfg, w).sites(ids, loc, ())[0]))
        self.clean(net)
