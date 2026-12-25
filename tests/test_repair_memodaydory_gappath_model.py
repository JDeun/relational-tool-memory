"""Synthetic checks for a single paired input shift and the existing layer-42 read."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_gap_model import paired_gap
    from rtm_repair_memodaydory_gappath_model import GapPath
    from rtm_repair_memodaydory_toggle_model import Toggle
    from test_repair_memodaydory_equal_model import setup
    from test_repair_memodaydory_isolate_model import batch


@unittest.skipIf(torch is None, "requires torch")
class GapWrite(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()
        self.shared = torch.tensor([True, True, False, False])
        self.enable = torch.tensor([True, True, False, True])

    def test_disabled_recovers_layer_42_and_preserves_other_paths(self):
        for dtype in (torch.float32, torch.float64):
            _, old, paths = setup(dtype)
            net = GapPath(old.c, old.w)
            params = paths["immediate"]
            expected = old.equal(self.ids, self.loc, "plain", None, self.shared)
            args = self.ids, self.loc, params, self.shared
            result = net.gap_path(*args, torch.zeros_like(self.enable), "soft")
            torch.testing.assert_close(result[:4], expected, atol=0, rtol=0)
            self.assertFalse(result[4].any())
            self.assertFalse(result[8].any())
            self.assertTrue(torch.equal(result[5], result[9]))
            other = Toggle(old.c, old.w)
            torch.testing.assert_close(
                net.toggle(*args, self.enable),
                other.toggle(*args, self.enable),
                rtol=0,
                atol=0,
            )

    def test_single_write_before_loop_and_exact_rounding_replay(self):
        finish = Toggle.finish
        trace = []

        def observe(self, original, loops, state=None, after=None):
            trace.append((original.clone(), state.clone(), loops))
            return finish(self, original, loops, state, after)

        pos = torch.arange(8), self.loc[:, 0]
        for dtype in (torch.float32, torch.float64):
            _, old, paths = setup(dtype)
            net = GapPath(old.c, old.w)
            params = paths["immediate"]
            plain = old.equal(self.ids, self.loc, "plain", None, self.shared)
            for mode in ("soft", "unit", "half"):
                for reverse in (False, True):
                    with (
                        self.subTest(dtype=dtype, mode=mode, reverse=reverse),
                        patch.object(Toggle, "finish", observe),
                        patch.object(core, "writer", side_effect=AssertionError),
                    ):
                        output = net.gap_path(
                            self.ids,
                            self.loc,
                            params,
                            self.shared,
                            self.enable,
                            mode,
                            reverse,
                        )
                        early, xend, gap, cap, planned, post = output[4:]
                        self.assertEqual(len(trace), 1)
                        original, state, loops = trace.pop()
                        self.assertEqual(loops, 1)
                        self.assertTrue(torch.equal(xend, original[pos]))
                        step, raw, limit = paired_gap(xend, params, mode)
                        step[~self.enable.repeat_interleave(2)] = 0
                        self.assertTrue(
                            torch.equal(planned, -step if reverse else step)
                        )
                        self.assertTrue(torch.equal(planned[::2], -planned[1::2]))
                        self.assertTrue(torch.equal(gap, raw))
                        self.assertTrue(torch.equal(cap, limit))
                        self.assertTrue(torch.equal(post, xend + planned))
                        self.assertTrue(torch.equal(early, post - xend))
                        self.assertTrue(torch.equal(post, state[pos]))
                        original[pos] += planned
                        self.assertTrue(torch.equal(original, state))
                        self.assertTrue((early[[0, 1, 6, 7]].norm(dim=1) > 0).all())
                        self.assertFalse(early[2:6].any())
                        self.assertFalse(torch.equal(output[3], plain[3]))
                        torch.testing.assert_close(
                            output[3][2:6], plain[3][2:6], atol=0, rtol=0
                        )

    def test_swapping_reports_swaps_each_row_and_preserves_pair_scalars(self):
        _, old, paths = setup(torch.float64)
        net = GapPath(old.c, old.w)
        args = paths["immediate"], self.shared, self.enable, "soft"
        peer = torch.arange(8) ^ 1
        original = net.gap_path(self.ids, self.loc, *args)
        swapped = net.gap_path(self.ids[peer], self.loc[peer], *args)
        for i, (before, after) in enumerate(zip(original, swapped, strict=True)):
            torch.testing.assert_close(
                after, before if i in (6, 7) else before[peer], atol=0, rtol=0
            )

    def test_bad_inputs_reentry_and_restoration(self):
        _, old, paths = setup(torch.float32)
        net = GapPath(old.c, old.w)
        w = paths["immediate"]
        args = self.ids, self.loc, w, self.shared, self.enable, "unit"
        expected = net.gap_path(*args)
        for invalid in (
            None,
            w[:2],
            (w[0][:, :1], w[1][:1, :1], w[2]),
            (*w[:2], -w[2]),
        ):
            with self.assertRaises(ValueError):
                net.gap_path(*args[:2], invalid, *args[3:])
        for flag in (
            None,
            self.enable.int(),
            self.enable[:, None],
            self.enable.to_sparse(),
            self.enable.to("meta"),
        ):
            with self.assertRaises(ValueError):
                net.gap_path(*args[:4], flag, "unit")
        with self.assertRaises(ValueError):
            net.gap_path(*args[:-1], "wrong")
        with self.assertRaises(ValueError):
            net.gap_path(*args, 1)
        with (
            patch.object(net, "_probe", side_effect=lambda _: net.gap_path(*args)),
            self.assertRaisesRegex(RuntimeError, "Reentrant"),
        ):
            net.gap_path(*args)
        for field in (
            "_gap_request",
            "_gap_trace",
            "_enabled_rows",
            "_early",
            "_equal_rows",
            "_h42",
            "_marks",
            "_audit",
            "_edit",
        ):
            self.assertIsNone(getattr(net, field))
        torch.testing.assert_close(net.gap_path(*args), expected, atol=0, rtol=0)
