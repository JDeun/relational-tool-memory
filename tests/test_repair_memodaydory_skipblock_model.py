"""A synthetic full-batch reference for the layer-16 to layer-26 shortcut."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import torch.nn.functional as F
    from rtm_repair_memodaydory_cut_model import Cut
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_row_model import PackedLast
    from rtm_repair_memodaydory_skipblock_model import SkipBlock


def update(h):
    return 0.0625 * (h.roll(1, dims=1) - h).tanh()


def manual(model, ids, loc, edit):
    """Execute the sparse schedule directly without Cut or SkipBlock."""
    with torch.no_grad():
        try:
            model._recall_request = ("base", None)
            state = model.encode(model.prepare(ids, loc))
            model._active = True
            pos = core.positions(loc)
            cond = model.conditions(1)[0]
            combined = state + state
            x = combined
            for j in (14, 15, 16):
                x = model.layer(x, j, cond)
            h16 = x[pos[:2]]
            if edit:
                x[pos[:2]] = h16 + update(h16)
            for j in (26, 27, 28, 29, 30, 31):
                x = model.layer(x, j, cond)
            h31 = x[pos[:2]]
            for j in range(32, 38):
                x = model.layer(x, j, cond)
            scale = F.softplus(model.w["model.state_update.base_alpha_raw"])
            step = (
                torch.sigmoid(model.linear("model.state_update.proj", combined)) * scale
            )
            proposal = state + step * (x - state)
            x = state + (model.linear("model.loop_seam.exit_gate", cond) + 1.0) * (
                proposal - state
            )
            for j in range(38, 52):
                x = model.layer(x, j, cond)
            z = model.norm(x) * model.w["model.norm_f.weight"]
            return h16, h31, core.margin(model, z, pos)
        finally:
            model._recall_request = model._recall_trace = None
            model._clear()


@unittest.skipIf(torch is None, "requires torch")
class SkipTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.cfg, self.weights, self.ids, self.loc, _ = fixture(torch.float32, 987712)
        self.net = SkipBlock(self.cfg, self.weights, chunk=2)

    def clean(self):
        self.assertFalse(
            self.net._skip_block or self.net._source_seen or self.net._active
        )
        for key in (
            "_cut_request",
            "_recall_request",
            "_recall_trace",
            "_ids",
            "_marks",
            "_encoded",
            "gather",
            "expand",
            "_restore",
            "_pad",
        ):
            self.assertIsNone(getattr(self.net, key), key)

    def same(self, actual, expected):
        self.assertTrue(
            torch.equal(
                actual.contiguous().view(torch.uint8),
                expected.contiguous().view(torch.uint8),
            )
        )

    def test_skip_schedule_and_partial_suffixes(self):
        ref = PackedLast(self.cfg, self.weights, chunk=2)
        saved = self.ids.clone(), self.loc.clone()
        layer = PackedLast.layer
        visits = []

        def track(net, x, j, cond=None):
            visits.append((j, len(x)))
            return layer(net, x, j, cond)

        for edit in (False, True):
            h16, h31, margin = manual(ref, self.ids, self.loc, edit)
            for rows in ([], [1], [1, 2, 4, 5, 7], list(range(8))):
                with self.subTest(rows=rows, edit=edit):
                    visits.clear()
                    calls = []

                    def writer(j, h, calls=calls, h16=h16, edit=edit):
                        calls.append(j)
                        self.same(h, h16)
                        step = update(h) if edit else None
                        h.fill_(float("nan"))
                        return step

                    def choose(j, h, calls=calls, h31=h31, rows=rows):
                        calls.append(j)
                        self.same(h, h31)
                        h.zero_()
                        return torch.tensor([i in rows for i in range(8)])

                    with patch.object(PackedLast, "layer", track):
                        keep, tail = self.net.skip(self.ids, self.loc, writer, choose)
                    self.assertEqual(calls, [16, 31])
                    self.assertEqual(
                        visits,
                        [(j, 8) for j in (*range(17), *range(26, 32))]
                        + [(j, len(rows)) for j in range(32, 52) if rows],
                    )
                    self.assertEqual(keep.tolist(), rows)
                    if len(rows) == 8:
                        self.same(tail, margin)
                    else:
                        torch.testing.assert_close(
                            tail, margin[keep], rtol=2e-5, atol=2e-5
                        )
                    self.assertTrue(torch.equal(tail > 0, margin[keep] > 0))
                    self.clean()
        self.same(self.ids, saved[0])
        self.same(self.loc, saved[1])

    def test_rollback_and_regular_cut(self):
        def keep(j, h):
            return torch.ones(8, dtype=torch.bool)

        def run(writer):
            result = self.net.skip(self.ids, self.loc, writer, keep)
            self.clean()
            return result[1]

        def writer(j, h):
            return update(h)

        base = run(None)
        changed = run(writer)
        self.assertFalse(torch.equal(base, changed))
        self.same(run(lambda j, h: torch.zeros_like(h)), base)
        self.same(run(writer), changed)

        def reenter(j, h):
            return self.net.skip(self.ids, self.loc, None, keep)

        with self.assertRaisesRegex(RuntimeError, "Overlapping"):
            run(reenter)
        self.clean()
        with self.assertRaises(ValueError):
            run(lambda j, h: h.double())
        self.clean()
        with self.assertRaises(ValueError):
            self.net.skip(self.ids, self.loc, None, lambda j, h: h)
        self.clean()
        self.same(run(None), base)
        args = self.ids, self.loc, 16, 31, None, keep
        fresh = Cut(self.cfg, self.weights, chunk=2).cut(*args)[1]
        self.assertFalse(torch.equal(fresh, base))
        self.same(self.net.cut(*args)[1], fresh)
        self.clean()
