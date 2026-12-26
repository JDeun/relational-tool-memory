"""Two-stage endpoint writes on small unregistered CPU fixtures."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_cut_model import Cut
    from rtm_repair_memodaydory_field_model import Field
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_site_model import Sites


def delta(a, b):
    return torch.tanh(a - b.roll(1, dims=1)) * 0.025


@unittest.skipIf(torch is None, "requires torch")
class FieldTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))

    def clean(self, net):
        self.assertFalse(net._active or net._source_seen)
        for name in (
            "_field_at",
            "_field_h",
            "_recall_request",
            "_recall_trace",
            "_cut_request",
            "_marks",
            "_encoded",
            "_ids",
            "gather",
            "expand",
        ):
            self.assertIsNone(getattr(net, name), name)

    def test_full_intervention_and_actual_partial_continuation(self):
        class Tracked(Field):
            def layer(self, x, j, cond=None):
                self.visits.append((j, len(x)))
                return super().layer(x, j, cond)

        for dtype, seed, eps in (
            (torch.float32, 729641, 2e-5),
            (torch.float64, 729642, 1e-12),
        ):
            cfg, w, ids, loc, _ = fixture(dtype, seed)
            net = Tracked(cfg, w)
            full = Sites(cfg, w)
            for sites in ((28, 31, 33), (25, 28, 30)):
                earlier, source, stop = sites

                def independent(j, h, earlier=earlier, source=source):
                    if j == earlier:
                        independent.previous = h
                    if j == source:
                        return delta(independent.previous, h)
                    return None

                expected, trace = full.sites(ids, loc, sites, independent)
                for rows in ([], [3], [0, 1, 3, 4, 7], list(range(8))):
                    with self.subTest(dtype=dtype, sites=sites, rows=rows):
                        mask = torch.tensor([i in rows for i in range(8)])
                        net.visits = []
                        calls = []

                        def writer(a, b, calls=calls):
                            self.assertNotEqual(
                                a.untyped_storage().data_ptr(),
                                b.untyped_storage().data_ptr(),
                            )
                            calls.append((a.clone(), b.clone()))
                            step = delta(a, b)
                            a.fill_(float("nan"))
                            b.zero_()
                            return step

                        def choose(j, h, calls=calls, mask=mask):
                            calls.append((j, h.clone()))
                            h.zero_()
                            return mask

                        keep, got = net.field(ids, loc, *sites, writer, choose)
                        self.assertEqual(len(calls), 2)
                        self.assertTrue(torch.equal(calls[0][0], trace[earlier]))
                        self.assertTrue(torch.equal(calls[0][1], trace[source]))
                        self.assertEqual(calls[1][0], stop)
                        self.assertTrue(torch.equal(calls[1][1], trace[stop]))
                        self.assertEqual(keep.tolist(), rows)
                        self.assertEqual(
                            net.visits,
                            [
                                (j, 8 if j <= stop else len(rows))
                                for j in range(52)
                                if j <= stop or rows
                            ],
                        )
                        tol = eps if len(rows) < 8 else 0
                        torch.testing.assert_close(
                            got, expected[keep], atol=tol, rtol=tol
                        )
                        self.assertTrue(torch.equal(got > 0, expected[keep] > 0))
                        self.clean(net)

    def test_nonlinearity_inversion_erasure_and_reapplication(self):
        cfg, w, ids, loc, _ = fixture(torch.float64, 729643)
        net = Field(cfg, w)
        all_rows = torch.ones(8, dtype=torch.bool)
        full = Sites(cfg, w)
        sites = (28, 31, 33)
        base, trace = full.sites(ids, loc, sites)

        def run(writer):
            seen = []

            def choose(j, h):
                seen.append(h)
                return all_rows

            _, margin = net.field(ids, loc, *sites, writer, choose)
            self.clean(net)
            return seen[0], margin

        first = run(delta)
        inverted = run(lambda a, b: -delta(a, b))
        erased = run(lambda a, b: None)
        no_op = run(None)
        replay = run(delta)
        # Both directions are applied to the very same unmodified source.
        # A nonlinear intervening layer need not preserve their midpoint.
        self.assertGreater(
            (first[0] + inverted[0] - 2 * trace[33]).abs().max().item(), 1e-10
        )
        self.assertFalse(torch.equal(first[1], inverted[1]))
        for actual, expected in (
            (replay, first),
            (erased, (trace[33], base)),
            (no_op, erased),
        ):
            for a, b in zip(actual, expected, strict=True):
                self.assertTrue(
                    torch.equal(
                        a.contiguous().view(torch.uint8),
                        b.contiguous().view(torch.uint8),
                    )
                )

    def test_invalid_writes_reentry_cleanup_and_regular_cut(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 729644)
        net = Field(cfg, w)

        def choose(j, h):
            return torch.arange(8) % 2 == 1

        def nested(a, b):
            return net.field(ids, loc, 25, 28, 30, None, choose)

        for sites in (
            (-1, 31, 33),
            (31, 31, 33),
            (32, 31, 33),
            (True, 31, 33),
            (28, 31, 31),
            (28, 31, 50),
        ):
            with self.assertRaises(ValueError):
                net.field(ids, loc, *sites, delta, choose)
            self.clean(net)
        for bad in (
            False,
            lambda a, b: a[0],
            lambda a, b: b.double(),
            lambda a, b: b.fill_(float("inf")),
        ):
            with self.assertRaises(ValueError):
                net.field(ids, loc, 25, 28, 30, bad, choose)
            self.clean(net)
        for writer, select in ((nested, choose), (delta, nested)):
            with self.assertRaisesRegex(RuntimeError, "Overlapping"):
                net.field(ids, loc, 25, 28, 30, writer, select)
            self.clean(net)
        args = ids, loc, 28, 30, None, choose
        expected = Cut(cfg, w).cut(*args)
        torch.testing.assert_close(net.cut(*args), expected, atol=0, rtol=0)
        torch.testing.assert_close(
            net.field(ids, loc, 25, 28, 30, None, choose), expected, atol=0, rtol=0
        )
        self.clean(net)
