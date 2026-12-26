"""Physical row selection before and after Dory's recurrent exit, on toy weights."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_cut_model import Cut
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_site_model import Sites


@unittest.skipIf(torch is None, "requires torch")
class CutTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))

    def clean(self, net):
        self.assertFalse(net._source_seen or net._active)
        for name in (
            "_cut_request",
            "_recall_request",
            "_recall_trace",
            "_marks",
            "_snapshot",
            "_encoded",
            "_ids",
            "gather",
            "expand",
            "_shared",
            "_restore",
            "_pad",
        ):
            self.assertIsNone(getattr(net, name), name)

    def test_physical_skip_and_margin_against_full_write(self):
        class Tracked(Cut):
            def layer(self, x, j, cond=None):
                self.calls.append((j, len(x)))
                y = super().layer(x, j, cond)
                if j == 42:
                    self.passive_rows = len(self._recall_trace[0])
                return y

            def linear(self, name, x):
                if name == "model.state_update.proj":
                    self.seam_rows.append(len(x))
                return super().linear(name, x)

        cases = (
            (0, 14, [1]),
            (5, 20, [0, 1, 2, 5, 7]),
            (5, 37, []),
            (20, 37, [3, 5]),
            (37, 38, [1, 2, 3, 4]),
            (34, 42, [4, 6, 7]),
            (42, 43, [0, 2, 4, 5, 6, 7]),
            (42, 49, list(range(8))),
            (48, 49, [0, 1, 2, 3, 4, 5, 7]),
            (0, 49, []),
        )
        for dtype, seed, tol in (
            (torch.float32, 779701, 2e-5),
            (torch.float64, 779702, 1e-12),
        ):
            cfg, w, ids, loc, heads = fixture(dtype, seed)
            full = Sites(cfg, w)
            net = Tracked(cfg, w)
            # Distinct dyads may have identical text. Retaining unpaired
            # singletons must not make them share a new prefix.
            ids[5], loc[5] = ids[3], loc[3]

            def delta(h, heads=heads):
                return h.norm(dim=1, keepdim=True) * 0.03 * heads[2]

            for source, exit_layer, indices in cases:
                with self.subTest(dtype=dtype, source=source, exit_layer=exit_layer):
                    net.calls, net.seam_rows, net.passive_rows = [], [], None
                    expected, trace = full.sites(
                        ids,
                        loc,
                        [source, exit_layer],
                        lambda j, h, s=source, fn=delta: fn(h) if j == s else None,
                    )
                    mask = torch.tensor([i in indices for i in range(8)])
                    seen = []

                    def write(j, h, seen=seen, fn=delta):
                        seen.append((j, h.clone()))
                        result = fn(h)
                        h.fill_(float("nan"))
                        return result

                    def select(j, h, seen=seen, mask=mask):
                        seen.append((j, h.clone()))
                        h.fill_(float("nan"))
                        return mask

                    keep, margin = net.cut(ids, loc, source, exit_layer, write, select)
                    self.assertEqual(keep.tolist(), indices)
                    self.assertEqual(keep.dtype, torch.long)
                    self.assertEqual(margin.dtype, dtype)
                    self.assertEqual([j for j, _ in seen], [source, exit_layer])
                    for j, h in seen:
                        self.assertTrue(torch.equal(h, trace[j]))
                    eps = 0 if len(indices) == 8 else tol
                    torch.testing.assert_close(
                        margin, expected[keep], atol=eps, rtol=eps
                    )
                    self.assertEqual(
                        net.calls,
                        [
                            (j, 8 if j <= exit_layer else len(indices))
                            for j in range(52)
                            if j <= exit_layer or indices
                        ],
                    )
                    self.assertEqual(
                        net.seam_rows,
                        [8] if exit_layer >= 38 else [len(indices)] if indices else [],
                    )
                    self.assertEqual(
                        net.passive_rows,
                        8 if exit_layer >= 42 else len(indices) or None,
                    )
                    self.clean(net)

    def test_zero_delta_noop_and_normal_suffix_reuse(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 779703)
        net = Cut(cfg, w)
        expected = Sites(cfg, w).sites(ids, loc, ())[0]
        for write in (None, lambda j, h: None, lambda j, h: h.zero_()):
            keep, got = net.cut(
                ids, loc, 5, 21, write, lambda j, h: torch.ones(8, dtype=torch.bool)
            )
            self.assertTrue(torch.equal(got, expected))
            self.assertEqual(keep.tolist(), list(range(8)))
            self.clean(net)
        keep, got = net.suffix(ids, loc, None, "base", lambda h: torch.arange(8) == 3)
        self.assertEqual(keep.tolist(), [3])
        torch.testing.assert_close(got, expected[keep], atol=2e-5, rtol=2e-5)
        self.clean(net)

    def test_validate_and_cleanup_on_errors(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 779704)
        net = Cut(cfg, w)

        def mask(j, h):
            return torch.zeros(8, dtype=torch.bool)

        for source, cut in (
            (True, 14),
            (-1, 14),
            (0, 13),
            (14, 14),
            (15, 14),
            (0, 50),
            (0, 14.0),
        ):
            with self.assertRaises(ValueError):
                net.cut(ids, loc, source, cut, None, mask)
        for write in (
            False,
            lambda j, h: h[0],
            lambda j, h: h.double(),
            lambda j, h: h.fill_(float("nan")),
        ):
            with self.assertRaises(ValueError):
                net.cut(ids, loc, 5, 14, write, mask)
            self.clean(net)
        for bad in (
            torch.ones(4, dtype=torch.long),
            torch.ones(8),
            torch.zeros(8, dtype=torch.bool, device="meta"),
        ):
            with self.assertRaises(ValueError):
                net.cut(ids, loc, 5, 14, None, lambda j, h, bad=bad: bad)
            self.clean(net)

        def nested(j, h):
            return net.cut(ids, loc, 5, 21, None, mask)

        with self.assertRaisesRegex(RuntimeError, "Overlapping"):
            net.cut(ids, loc, 1, 14, nested, mask)
        self.clean(net)
        with self.assertRaisesRegex(RuntimeError, "Overlapping"):
            net.cut(ids, loc, 1, 46, None, nested)
        self.clean(net)
