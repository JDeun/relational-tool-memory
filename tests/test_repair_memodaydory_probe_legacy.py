"""Synthetic branch and margin parity against full independent Writer calls."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_probe_legacy import legacy
    from rtm_repair_memodaydory_row_model import PackedLast
    from rtm_repair_memodaydory_slope_write import Writer


@unittest.skipIf(torch is None, "requires torch")
class LegacyTests(unittest.TestCase):
    def same(self, a, b):
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.dtype, torch.float32)
        self.assertTrue(
            torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )
        )

    def test_independent_writer_calls(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        for cls, seed in ((Writer, 987561), (PackedLast, 987562)):
            cfg, w, ids, loc, heads = fixture(torch.float32, seed)
            net = cls(cfg, w, chunk=2)
            margin, h, *_ = net.recall(ids.clone(), loc.clone(), None, "base")
            old = h.clone()
            result = legacy(h, heads)
            self.same(h, old)
            self.assertEqual(
                set(result), {"average", "proxy", "vote", "gate", "delta", "amplitude"}
            )
            self.assertTrue(result["delta"].any())
            _, h2, delta, _, gate, _, _, amplitude = net.write(
                ids.clone(), loc.clone(), *heads, "learned"
            )
            self.same(h, h2)
            for key, ref in (
                ("delta", delta),
                ("gate", gate),
                ("amplitude", amplitude),
            ):
                self.same(result[key], ref)
            for mode in ("average", "proxy", "vote"):
                actual, _, _, _, _, base, _, _ = net.write(
                    ids.clone(), loc.clone(), *heads, mode
                )
                self.same(margin, base)
                change = result[mode]
                self.same(torch.where(change != 0, margin + change, margin), actual)

    def test_threshold_clip_and_invalid_shapes(self):
        _, _, _, _, heads = fixture(torch.float32, 987563)
        h = torch.eye(8)
        rel = heads[0].zero_()
        for value, expected in (
            (0.249, 0.0),
            (-0.25, -0.25),
            (0.25, 0.25),
            (-3.0, -1.0),
            (2.0, 1.0),
        ):
            rel[-1] = value
            result = legacy(h, heads)
            self.same(result["gate"], torch.full((4,), expected))
            if not expected:
                for x in result.values():
                    self.assertFalse(x.any())
        for invalid in (h[:7], h.double(), h * float("nan")):
            with self.assertRaises(ValueError):
                legacy(invalid, heads)
        with self.assertRaises(ValueError):
            legacy(h, (*heads[:2], 2 * heads[2], *heads[3:]))
