"""Synthetic single-pass checks for both scalar Dory paired gap controls."""

import unittest
from unittest.mock import patch

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_gapdirect_model import gap_direct
    from rtm_repair_memodaydory_gappath_model import GapPath
    from rtm_repair_memodaydory_isolate_model import _paired_features
    from rtm_repair_memodaydory_toggle_model import Toggle
    from test_repair_memodaydory_equal_model import setup
    from test_repair_memodaydory_isolate_model import batch


def scalar_map(d, dtype, full):
    width = 2 * d if full else d
    w = torch.linspace(-1, 2, width + 1, dtype=dtype)[:, None]
    return w, torch.ones(1, 1, dtype=dtype), torch.tensor([0.7], dtype=dtype)


@unittest.skipIf(torch is None, "requires torch")
class DirectGap(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()
        self.mask = torch.tensor([True, True, False, True])
        self.peer = torch.arange(8) ^ 1

    def test_half_is_clipped_half_difference_of_unclipped_scalar_predictions(self):
        _, old, _ = setup(torch.float64)
        net = GapPath(old.c, old.w)
        raw, _, _ = old.isolate(self.ids, self.loc, "base")
        x = old.encode(old.prepare(self.ids, self.loc))
        pos = core.positions(self.loc)
        xend, report = x[pos[:2]], x[pos[0], pos[2]]
        full_features = _paired_features(x, pos)
        old._clear()
        d = xend.size(1)
        for full in (False, True):
            params = scalar_map(d, x.dtype, full)
            features = (
                full_features
                if full
                else torch.cat((F.normalize(xend, dim=-1), x.new_ones(8, 1)), dim=1)
            )
            prediction = (features @ params[0]).squeeze(-1)
            change = (prediction - prediction[self.peer]) / 2
            norm = xend.norm(dim=-1)
            cap = 0.05 * torch.minimum(norm[::2], norm[1::2]) * params[2]
            limit = cap.repeat_interleave(2)
            expected = change.clamp(-limit, limit)
            with (
                patch.object(net, "encode", wraps=net.encode) as encode,
                patch.object(net, "finish", wraps=net.finish) as finish,
                patch.object(core, "writer", side_effect=AssertionError),
                patch.object(net, "_probe", side_effect=AssertionError),
            ):
                scores, base, adjust, end, rep, gap, bound = gap_direct(
                    net, self.ids, self.loc, params, torch.ones_like(self.mask), "half"
                )
            encode.assert_called_once()
            finish.assert_called_once()
            original, loops, state = finish.call_args.args
            self.assertIs(original, state)
            self.assertEqual(loops, 1)
            torch.testing.assert_close(
                (base, end, rep, bound), (raw, xend, report, cap), atol=0, rtol=0
            )
            unit = F.normalize(xend, dim=-1)
            torch.testing.assert_close(gap, (unit[::2] - unit[1::2]).norm(dim=-1))
            torch.testing.assert_close(adjust, expected, atol=1e-14, rtol=1e-14)
            torch.testing.assert_close(scores, raw + adjust, atol=0, rtol=0)
            self.assertTrue(adjust.any())
            self.assertTrue(torch.equal(adjust[::2], -adjust[1::2]))

    def test_masks_swaps_and_bias_removal(self):
        _, old, _ = setup(torch.float32)
        net = Toggle(old.c, old.w)
        raw, _, _ = old.isolate(self.ids, self.loc, "base")
        active = self.mask.repeat_interleave(2)
        for full in (False, True):
            params = scalar_map(
                old.w["model.embed_tokens.weight"].shape[1], raw.dtype, full
            )
            args = net, self.ids, self.loc, params
            off = gap_direct(*args, torch.zeros_like(self.mask))
            self.assertTrue(torch.equal(off[0], raw))
            self.assertFalse(off[2].any())
            for mode in ("soft", "unit", "half"):
                on = gap_direct(*args, torch.ones_like(self.mask), mode)
                result = gap_direct(*args, self.mask, mode)
                scores, base, adjust = result[:3]
                self.assertTrue(torch.equal(base, raw))
                self.assertTrue(torch.equal(scores[active], on[0][active]))
                self.assertTrue(torch.equal(scores[~active], raw[~active]))
                self.assertFalse(adjust[~active].any())
                self.assertFalse(adjust[2:4].any())
                self.assertTrue(torch.equal(adjust[::2], -adjust[1::2]))
                self.assertEqual(
                    [t.shape for t in result],
                    [(8,), (8,), (8,), (8, 8), (8, 8), (4,), (4,)],
                )
                other = (params[0].clone(), *params[1:])
                other[0][-1] += 100
                swapped = gap_direct(
                    net,
                    self.ids[self.peer],
                    self.loc[self.peer],
                    other,
                    self.mask,
                    mode,
                )
                for i, (a, b) in enumerate(zip(result, swapped, strict=True)):
                    torch.testing.assert_close(
                        b, a[self.peer] if i < 5 else a, atol=0, rtol=0
                    )

    def test_validation_reentry_and_recovery(self):
        _, old, paths = setup(torch.float32)
        net = GapPath(old.c, old.w)
        w, v, sigma = scalar_map(8, torch.float32, False)
        args = net, self.ids, self.loc, (w, v, sigma), self.mask
        expected = gap_direct(*args)
        for invalid in (
            None,
            paths["immediate"],
            (w, v),
            (w[:-1], v, sigma),
            (w, v[0], sigma),
            (w, v, -sigma),
            (w.double(), v, sigma),
            (w, v, sigma * torch.nan),
        ):
            with self.assertRaises(ValueError):
                gap_direct(*args[:3], invalid, self.mask)
        for mask in (
            None,
            self.mask.int(),
            self.mask.to_sparse(),
            self.mask[:, None],
            self.mask.to("meta"),
        ):
            with self.assertRaises(ValueError):
                gap_direct(*args[:-1], mask)
        with self.assertRaises(ValueError):
            gap_direct(*args, "invalid")
        loc = self.loc.clone()
        loc[0, 2] -= 1
        with self.assertRaises(ValueError):
            gap_direct(net, self.ids, loc, *args[3:])
        with self.assertRaises(ValueError):
            gap_direct(net, self.ids[:6], self.loc[:6], *args[3:])
        with (
            patch.object(net, "finish", side_effect=lambda *_: gap_direct(*args)),
            self.assertRaisesRegex(RuntimeError, "Reentrant"),
        ):
            gap_direct(*args)
        self.assertFalse(net._active)
        for key in (
            "_marks",
            "_encoded",
            "_snapshot",
            "_edit",
            "_gap_request",
            "_gap_trace",
        ):
            self.assertIsNone(getattr(net, key))
        torch.testing.assert_close(gap_direct(*args), expected, atol=0, rtol=0)
