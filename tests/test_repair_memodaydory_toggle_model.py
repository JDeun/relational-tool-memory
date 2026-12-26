"""Independent toy checks for report differences and the initial write mask."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_equal_model import Equal
    from rtm_repair_memodaydory_toggle_model import Toggle, signal
    from test_repair_memodaydory_equal_model import setup
    from test_repair_memodaydory_isolate_model import batch


@unittest.skipIf(torch is None, "requires torch")
class ToggleSignal(unittest.TestCase):
    def test_measurement_and_other_text_are_separate(self):
        a = "Green light after 600 ms."
        b = "Green light after 601 ms."
        c = "Report: Green light after 600 ms."
        numeric = "Is the lag less than 1 s?"
        other = "Is the light green?"
        records = [(numeric, a, b), (other, a, b), (numeric, a, c), (other, a, c)]
        expected = torch.tensor([True, False, False, True])
        for rows in (records, [(q, y, x) for q, x, y in records]):
            actual = signal(rows)
            self.assertEqual(actual.dtype, torch.bool)
            self.assertEqual(actual.device.type, "cpu")
            self.assertTrue(torch.equal(actual, expected))

    def test_literal_units_prefixes_and_suffixes(self):
        q = "너비가 1 m 미만인가요?"
        other = "파란색인가요?"
        a = "폭은 80 cm이고 파란색이다."
        records = [
            (q, a, a.replace("cm", "ms")),
            (q, a, a.replace("80", "080")),
            (other, a, a.replace("80 cm", "400 ms")),
            (other, a, a.replace("파란", "검은")),
        ]
        self.assertEqual(signal(records).tolist(), [True, True, False, True])

    def test_invalid_reports_and_questions(self):
        good = ("Green?", "10 min", "20 min")
        for bad in (
            [good] * 3,
            [(good[0], good[1])] * 4,
            [("", "1 min", "2 min")] * 4,
            [("Green?", "none", "2 min")] * 4,
            [("Green?", "1 min", "2 min or 3 min")] * 4,
            [("Green?", "0 min", "2 min")] * 4,
            [("Over 1 year?", "1 min", "2 min")] * 4,
        ):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                signal(bad)


@unittest.skipIf(torch is None, "requires torch")
class ToggleModel(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()
        self.shared = torch.tensor([True, True, False, False])
        self.mask = torch.tensor([False, True, True, False])

    def test_mixed_masks_exactly_recover_frozen_pair_outputs(self):
        for dtype in (torch.float32, torch.float64):
            _, old, paths = setup(dtype)
            net = Toggle(old.c, old.w)
            params = paths["immediate"]
            args = self.ids, self.loc
            enabled = old.equal(*args, "immediate", params, self.shared)
            disabled = old.equal(*args, "plain", None, self.shared)
            masks = (
                torch.ones_like(self.mask),
                torch.zeros_like(self.mask),
                self.mask,
                ~self.mask,
            )
            for mask in masks:
                with self.subTest(dtype=dtype, mask=mask):
                    rows = mask.repeat_interleave(2)
                    result = net.toggle(*args, params, self.shared, mask)
                    for x, on, off in zip(result[:4], enabled, disabled, strict=True):
                        torch.testing.assert_close(x[rows], on[rows], rtol=0, atol=0)
                        torch.testing.assert_close(x[~rows], off[~rows], rtol=0, atol=0)
                    early = result[4]
                    self.assertEqual(early.shape, enabled[3].shape)
                    self.assertEqual(early.dtype, dtype)
                    self.assertTrue((early[~rows] == 0).all())
                    self.assertTrue((early[rows].norm(dim=1) > 0).all())
                    self.assertTrue((result[2][:4, 1] == -1).all())
                    self.assertTrue((result[2][4:, 1] >= 0).all())

    def test_actual_writer_direction_and_mask_reach_recurrent_input(self):
        _, old, paths = setup(torch.float64)
        net = Toggle(old.c, old.w)
        params = paths["immediate"]
        finish = Equal.finish
        before_after = []

        def observe(self, original, loops, state=None, after=None):
            before_after.append((original.clone(), state.clone()))
            return finish(self, original, loops, state, after)

        with patch.object(Equal, "finish", observe):
            *_, early = net.toggle(self.ids, self.loc, params, self.shared, self.mask)
        self.assertEqual(len(before_after), 1)
        original, state = before_after[0]
        pos = torch.arange(8), self.loc[:, 0]
        torch.testing.assert_close(early, (state - original)[pos], atol=0, rtol=0)
        expected = original.clone()
        for i, end in enumerate(self.loc[:, 0]):
            if not self.mask[i // 2]:
                continue
            h = original[i, end]
            feature = torch.cat((h / h.norm(), h.new_ones(1)))
            vector = (feature @ params[0]) @ params[1]
            budget = 0.05 * float(h.norm())
            expected[i, end] += vector * min(
                1, budget / max(float(vector.norm()), 1e-12)
            )
        torch.testing.assert_close(state, expected, rtol=1e-12, atol=1e-12)

    def test_reentry_failure_and_cleanup(self):
        _, old, paths = setup(torch.float32)
        net = Toggle(old.c, old.w)
        args = self.ids, self.loc, paths["immediate"], self.shared, self.mask
        expected = net.toggle(*args)
        with (
            patch.object(net, "_probe", side_effect=lambda _: net.toggle(*args)),
            self.assertRaisesRegex(RuntimeError, "Reentrant"),
        ):
            net.toggle(*args)
        for field in (
            "_enabled_rows",
            "_early",
            "_equal_rows",
            "_h42",
            "_marks",
            "_audit",
            "_edit",
        ):
            self.assertIsNone(getattr(net, field))
        for invalid in (
            None,
            self.mask.tolist(),
            self.mask.int(),
            self.mask[:, None],
            self.mask.to("meta"),
            self.mask.to_sparse(),
        ):
            with self.assertRaises(ValueError):
                net.toggle(*args[:-1], invalid)
        with self.assertRaises(ValueError):
            net.toggle(*args[:3], self.shared.int(), self.mask)
        with self.assertRaises(ValueError):
            net.toggle(self.ids, self.loc, None, self.shared, ~self.mask)
        torch.testing.assert_close(net.toggle(*args), expected, rtol=0, atol=0)
        plain = self.ids, self.loc, "plain", None, self.shared
        torch.testing.assert_close(net.equal(*plain), old.equal(*plain), rtol=0, atol=0)
