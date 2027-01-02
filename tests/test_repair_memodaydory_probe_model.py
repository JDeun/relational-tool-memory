"""Synthetic tests of the shared-prefix audit against separate full forwards."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_probe_model import Audit
    from rtm_repair_memodaydory_site_model import Sites


def change(a, b):
    return 0.1 * torch.tanh(a.roll(1, dims=1) - b)


@unittest.skipIf(torch is None, "requires torch")
class AuditTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        cfg, weights, self.ids, self.loc, _ = fixture(torch.float32, 987401)
        self.net = Audit(cfg, weights, chunk=2)
        self.full = Sites(cfg, weights, chunk=2)

    def same(self, a, b):
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.dtype, torch.float32)
        self.assertEqual(a.device.type, "cpu")
        self.assertTrue(
            torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )
        )

    def clean(self):
        self.assertFalse(self.net._active)
        for key in (
            "_branch_request",
            "_recall_trace",
            "_recall_request",
            "_marks",
            "_ids",
            "gather",
            "expand",
        ):
            self.assertIsNone(getattr(self.net, key), key)

    def test_independent_trajectories_and_branch_isolation(self):
        plain, trace = self.full.sites(self.ids, self.loc, (25, 27, 31, 42))
        expected = change(trace[25], trace[27])
        legacy = change(trace[42], -trace[42])
        calls = []

        def writer(a, b):
            calls.append(27)
            step = change(a, b)
            a.fill_(float("nan"))
            b.zero_()
            return step

        def old(h):
            calls.append(42)
            step = change(h, -h)
            h.zero_()
            return step

        got = self.net.audit(self.ids, self.loc, writer, old)
        self.assertEqual(calls, [27, 42])
        self.assertEqual(
            set(got),
            {
                "h25",
                "h27",
                "h31",
                "h42",
                "delta",
                "legacyDelta",
                "margin",
                "positive",
                "reverse",
                "erase",
                "reapply",
                "legacyMargin",
                "zeroMargin",
            },
        )
        for j, h in trace.items():
            self.same(got[f"h{j}"], h)
        self.same(got["margin"], plain)
        self.same(got["zeroMargin"], plain)
        self.same(got["delta"], expected)
        self.same(got["legacyDelta"], legacy)
        self.same(got["erase"], trace[31])
        self.same(got["reapply"], got["positive"])
        for name, step in (("positive", expected), ("reverse", -expected)):
            _, other = self.full.sites(
                self.ids,
                self.loc,
                (27, 31),
                lambda j, h, step=step: step if j == 27 else None,
            )
            self.same(got[name], other[31])
            self.assertFalse(torch.equal(got[name], trace[31]))
        old_margin, _ = self.full.sites(self.ids, self.loc, (42,), lambda j, h: legacy)
        self.same(got["legacyMargin"], old_margin)
        self.assertFalse(torch.equal(old_margin, plain))
        self.clean()

    def test_bad_writes_reentry_and_recovery(self):
        def nested(h):
            return self.net.audit(self.ids, self.loc, change, torch.zeros_like)

        def abort(h):
            raise RuntimeError("callback failed")

        for invalid in (
            lambda a, b: b.double(),
            lambda a, b: a[1:],
            lambda a, b: b.fill_(float("inf")),
        ):
            with self.assertRaises(ValueError):
                self.net.audit(self.ids, self.loc, invalid, torch.zeros_like)
            self.clean()
        for callback, message in ((nested, "Overlapping"), (abort, "callback failed")):
            with self.assertRaisesRegex(RuntimeError, message):
                self.net.audit(self.ids, self.loc, change, callback)
            self.clean()
        got = self.net.audit(
            self.ids, self.loc, lambda a, b: torch.zeros_like(b), torch.zeros_like
        )
        for name in ("positive", "reverse", "erase", "reapply"):
            self.same(got[name], got["h31"])
        self.same(got["legacyMargin"], got["margin"])
        self.clean()
