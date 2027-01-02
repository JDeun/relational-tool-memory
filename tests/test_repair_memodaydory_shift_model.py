"""Narrowed replays versus independent full and selected synthetic forwards."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_cascade_rows import narrow
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_row_model import PackedLast
    from rtm_repair_memodaydory_shift_model import Shift
    from rtm_repair_memodaydory_site_model import Sites

LAYERS = (16, 20, 22, 25, 27, 31, 42)


def displacement(h):
    return 0.125 * (h - h.roll(1, dims=1)).tanh()


def selected_forward(net, ids, loc, delta, mask):
    """A separate manual route using the independent cascade remapping."""
    keep = mask.nonzero().flatten()
    result = torch.zeros_like(delta)
    if not len(keep):
        return result
    with torch.no_grad():
        try:
            net._recall_request = ("base", None)
            state = net.encode(net.prepare(ids, loc))
            net._active = True
            x = state + state
            cond = net.conditions(1)[0]
            for j in range(net.start, 26):
                x = net.layer(x, j, cond)
            pos = core.positions(loc)[:2]
            net._recall_trace = (x[pos],)
            x[pos] = torch.where(delta != 0, x[pos] + delta, x[pos])
            narrow(net, keep)
            x = x.index_select(0, keep)
            for j in range(26, 32):
                x = net.layer(x, j, cond)
            result[keep] = x[core.positions(net._marks)[:2]]
            return result
        finally:
            net._recall_request = net._recall_trace = None
            net._clear()


@unittest.skipIf(torch is None, "requires torch")
class ShiftTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        cfg, w, self.ids, self.loc, _ = fixture(torch.float32, 987856)
        self.net = Shift(cfg, w, chunk=2)
        self.full = Sites(cfg, w, chunk=2)
        self.ref = PackedLast(cfg, w, chunk=2)

    def same(self, a, b):
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.dtype, b.dtype)
        self.assertTrue(
            torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )
        )

    def clean(self):
        self.assertFalse(self.net._active)
        for attr in (
            "_shift_request",
            "_recall_request",
            "_recall_trace",
            "_ids",
            "_marks",
            "_snapshot",
            "_shared",
            "gather",
            "expand",
            "_restore",
            "_pad",
            "prefix",
            "_encoded",
        ):
            self.assertIsNone(getattr(self.net, attr), attr)

    def test_private_partial_replays_and_passive_path(self):
        base, trace = self.full.sites(self.ids, self.loc, LAYERS)
        legacy_delta = displacement(trace[42])
        old, _ = self.full.sites(self.ids, self.loc, (42,), lambda j, h: legacy_delta)
        self.assertFalse(torch.equal(base, old))
        for keep in ([], [1], [1, 2, 4, 5, 7], list(range(8))):
            with self.subTest(keep=keep):
                mask = torch.tensor([i in keep for i in range(8)])
                step = displacement(trace[25])
                step[~mask] = 0
                calls = []
                original = {}

                def write(h, mask=mask, step=step, calls=calls, original=original):
                    self.same(h, trace[25])
                    calls.append(25)
                    for key in (
                        "gather",
                        "expand",
                        "_ids",
                        "_marks",
                        "_restore",
                        "_snapshot",
                        "_pad",
                        "prefix",
                        "_shared",
                    ):
                        original[key] = getattr(self.net, key)
                    h.fill_(float("nan"))
                    return step, mask

                def legacy(h, calls=calls, original=original):
                    calls.append(42)
                    self.same(h, trace[42])
                    for key, value in original.items():
                        self.assertIs(getattr(self.net, key), value)
                    h.zero_()
                    return legacy_delta

                with patch.object(
                    self.net, "_replay", wraps=self.net._replay
                ) as replay:
                    r = self.net.audit(self.ids, self.loc, write, legacy)
                    self.assertEqual(
                        [len(c.args[0]) for c in replay.call_args_list],
                        ([len(keep)] * 4 if keep else []) + [8, 8],
                    )
                self.assertEqual(calls, [25, 42])
                self.assertEqual(
                    set(r),
                    {
                        *(f"h{j}" for j in LAYERS),
                        "selected",
                        "delta",
                        "positive",
                        "reverse",
                        "erase",
                        "reapply",
                        "plain",
                        "margin",
                        "legacyDelta",
                        "legacyMargin",
                        "zeroMargin",
                    },
                )
                self.clean()
                self.same(r["selected"], mask)
                self.same(r["delta"], step)
                self.same(r["legacyDelta"], legacy_delta)
                self.same(r["margin"], base)
                self.same(r["zeroMargin"], base)
                self.same(r["legacyMargin"], old)
                self.same(r["erase"], r["plain"])
                self.assertNotEqual(r["erase"].data_ptr(), r["plain"].data_ptr())
                self.same(r["reapply"], r["positive"])
                for j, h in trace.items():
                    self.same(r[f"h{j}"], h)
                for name, move in (
                    ("positive", step),
                    ("reverse", -step),
                    ("erase", torch.zeros_like(step)),
                ):
                    ref = selected_forward(self.ref, self.ids, self.loc, move, mask)
                    self.same(r[name], ref)
                    _, full = self.full.sites(
                        self.ids,
                        self.loc,
                        (25, 31),
                        lambda j, h, move=move: move if j == 25 else None,
                    )
                    torch.testing.assert_close(
                        r[name][mask], full[31][mask], rtol=2e-5, atol=2e-5
                    )
                    self.assertFalse(r[name][~mask].any())

    def test_extra_controls_replay_independent_rows_once(self):
        base, trace = self.full.sites(self.ids, self.loc, LAYERS)
        mask = torch.arange(8) % 2 == 0
        step = displacement(trace[25]) * mask[:, None]
        original = self.net.audit(
            self.ids, self.loc, lambda _: (step, mask), torch.zeros_like
        )
        for rows in (([1, 4, 7], [2, 5]), ([], list(range(8)))):
            extras = {}
            sizes = []
            for name, keep, scale in zip(
                ("corrected", "single"), rows, (-0.5, 1.5), strict=True
            ):
                selected = torch.tensor([j in keep for j in range(8)])
                move = scale * displacement(trace[25]) * selected[:, None]
                extras[name] = move.requires_grad_(), selected
                if keep:
                    sizes.append(len(keep))
            with patch.object(self.net, "_replay", wraps=self.net._replay) as replay:
                result = self.net.audit(
                    self.ids,
                    self.loc,
                    lambda _, extras=extras: (step, mask, extras),
                    torch.zeros_like,
                )
            self.clean()
            self.assertEqual(
                [len(c.args[0]) for c in replay.call_args_list],
                [4] * 4 + sizes + [8, 8],
            )
            self.assertEqual(set(result), set(original) | set(extras))
            self.same(result["margin"], base)
            for name, value in original.items():
                self.same(result[name], value)
            for name, (delta, selected) in extras.items():
                ref = selected_forward(self.ref, self.ids, self.loc, delta, selected)
                self.same(result[name], ref)
                self.assertFalse(result[name].requires_grad)
                self.assertFalse(result[name][~selected].any())

    def test_invalid_extra_controls(self):
        mask = torch.arange(8) % 2 == 0
        z = torch.zeros((8, self.net.w["model.embed_tokens.weight"].shape[1]))
        valid = z, mask
        for bad in (
            None,
            {},
            {"corrected": valid},
            {"corrected": valid, "single": valid, "unknown": valid},
            {"corrected": valid, "single": (z,)},
            {"corrected": (z.double(), mask), "single": valid},
            {"corrected": valid, "single": (z, mask.long())},
            {"corrected": (torch.ones_like(z), mask), "single": valid},
        ):
            with self.assertRaises(ValueError):
                self.net.audit(
                    self.ids,
                    self.loc,
                    lambda _, bad=bad: (z, mask, bad),
                    torch.zeros_like,
                )
            self.clean()

    def test_invalid_selection_reentry_exception_and_recovery(self):
        ids, loc = self.ids, self.loc

        def run(write):
            return self.net.audit(ids, loc, write, torch.zeros_like)

        mask = torch.arange(8) % 2 == 1
        for bad in (
            lambda h: (h, mask),
            lambda h: (h.zero_(), mask.long()),
            lambda h: (h.zero_(), mask[1:]),
            lambda h: (h.double(), mask),
            lambda h: (h.fill_(float("nan")), mask),
        ):
            with self.assertRaises(ValueError):
                run(bad)
            self.clean()

        def nested(h):
            return run(nested)

        with self.assertRaisesRegex(RuntimeError, "Overlapping"):
            run(nested)
        self.clean()

        def zero(h):
            return h.zero_(), mask

        with (
            patch.object(
                self.net, "_replay", side_effect=RuntimeError("injected failure")
            ),
            self.assertRaisesRegex(RuntimeError, "injected failure"),
        ):
            run(zero)
        self.clean()
        recovered = run(zero)
        self.same(recovered["positive"], recovered["plain"])
        self.same(recovered["margin"], recovered["legacyMargin"])
        self.clean()
