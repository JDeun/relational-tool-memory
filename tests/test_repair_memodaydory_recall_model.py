"""Tiny paired CPU reads for the learned layer-42 gate and direct controls."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_recall_model as model
    from rtm_repair_memodaydory_contrast_model import correction
    from rtm_repair_memodaydory_gappath_model import GapPath
    from test_repair_memodaydory_equal_model import setup
    from test_repair_memodaydory_isolate_model import batch


def reader(dtype):
    _, old, paths = setup(dtype)
    net = model.Recall(old.c, old.w)
    weight = torch.zeros(
        2 * old.w["model.embed_tokens.weight"].shape[1] + 2, dtype=dtype
    )
    return old, net, weight, paths["immediate"]


@unittest.skipIf(torch is None, "requires torch")
class RecallRead(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()
        self.shared = torch.tensor([True, True, False, False])

    def test_base_and_rule_match_existing_controls_without_initial_writer(self):
        for dtype in (torch.float32, torch.float64):
            old, net, _, _ = reader(dtype)
            args = self.ids, self.loc
            expected, _, _ = old.isolate(*args, "base")
            with (
                patch.object(core, "writer", side_effect=AssertionError),
                patch.object(core, "shifted", side_effect=AssertionError),
                patch.object(model, "features", side_effect=AssertionError),
                patch.object(net, "_probe", side_effect=AssertionError),
                patch.object(net, "finish", wraps=net.finish) as finish,
            ):
                base, hidden, delta, raw, gate, before = net.recall(*args, None, "base")
            finish.assert_called_once()
            original, loops, state, _ = finish.call_args.args
            self.assertIs(original, state)
            self.assertEqual(loops, 1)
            self.assertTrue(torch.equal(base, expected))
            self.assertTrue(torch.equal(base, before))
            for v in (delta, raw, gate):
                self.assertFalse(v.any())
            for rule in (None, self.shared):
                mask = torch.zeros_like(self.shared) if rule is None else rule
                s, d, diag, h = old.equal(*args, "plain", None, mask)
                out = net.recall(*args, rule, "rule")
                c = diag[::2, 1]
                torch.testing.assert_close(out, (s, h, d, c, c, s), rtol=0, atol=0)
                self.assertTrue(torch.equal(h, hidden))

    def test_symmetric_features_and_exchange(self):
        tiny = torch.tensor(
            [[0.0, 0.0], [0.0, 0.0], [3.0, 4.0], [-3.0, 4.0]], dtype=torch.float64
        )
        expected = tiny.new_tensor([[0, 0, 0, 0, 0, 1], [0, 1, 1, 0, 2.4, 1]])
        torch.testing.assert_close(model.features(tiny), expected)
        _, net, w, _ = reader(torch.float64)
        w.copy_(torch.linspace(-1.0, 1.0, len(w), dtype=w.dtype))
        peer = torch.arange(8) ^ 1
        original = net.recall(self.ids, self.loc, w, "learned")
        swapped = net.recall(self.ids[peer], self.loc[peer], w, "learned")
        for idx, (x, y) in enumerate(zip(original, swapped, strict=True)):
            torch.testing.assert_close(
                y, x if idx in (3, 4) else x[peer], atol=0, rtol=0
            )
        h = original[1]
        reference = []
        for a, b in zip(h[::2], h[1::2], strict=True):
            plus, minus = a + b, (a - b).abs()
            ratio = 4 * minus.norm() / (a.norm() + b.norm()).clamp_min(1e-12)
            row = torch.cat(
                (
                    plus / plus.norm().clamp_min(1e-12),
                    minus / minus.norm().clamp_min(1e-12),
                    ratio[None],
                    a.new_ones(1),
                )
            )
            reference.append(row @ w)
        torch.testing.assert_close(original[3], torch.stack(reference))

    def test_signed_bounded_write_and_actual_layer(self):
        layer = GapPath.layer
        captures = []

        def capture(self, x, j, cond=None):
            out = layer(self, x, j, cond)
            if j == 42:
                captures.append((out.clone(), out))
            return out

        for dtype in (torch.float32, torch.float64):
            _, net, w, _ = reader(dtype)
            w[-1] = 0.5
            args = self.ids, self.loc, w
            with patch.object(GapPath, "layer", capture):
                result = net.recall(*args, "learned")
            s, h, delta, raw, g, before = result
            self.assertEqual(len(captures), 1)
            original, sent = captures.pop()
            pos = torch.arange(8), self.loc[:, 0]
            self.assertTrue(torch.equal(h, original[pos]))
            original[pos] += delta
            torch.testing.assert_close(sent, original, rtol=0, atol=0)
            self.assertTrue(torch.equal(s, before))
            self.assertTrue((g == 0.5).all())
            self.assertTrue(torch.equal(g, raw))
            d, _ = correction(h, torch.zeros(8, dtype=dtype), "always")
            self.assertTrue(d.any())
            self.assertTrue(torch.equal(delta, 0.5 * d))
            self.assertTrue(torch.equal(delta[::2], -delta[1::2]))
            self.assertFalse(delta[2:4].any())
            reverse = net.recall(*args, "reverse")
            torch.testing.assert_close(
                reverse[1:5], (h, -delta, raw, -g), rtol=0, atol=0
            )

    def test_direct_uses_same_gate_and_only_changes_final_margins(self):
        for dtype in (torch.float32, torch.float64):
            _, net, w, _ = reader(dtype)
            original, h, *_ = net.recall(self.ids, self.loc, None, "base")
            pair = original.reshape(4, 2)
            m = pair.mean(dim=1)
            d = (pair[:, 0] - pair[:, 1]) / 2
            for bias in (-0.5, 0.25, 1.5):
                w[-1] = bias
                for mode in ("direct", "directHard"):
                    s, x, delta, raw, g, before = net.recall(
                        self.ids, self.loc, w, mode
                    )
                    self.assertTrue(torch.equal(before, original))
                    self.assertTrue(torch.equal(x, h))
                    self.assertFalse(delta.any())
                    self.assertTrue((raw == bias).all())
                    self.assertTrue(torch.equal(g, raw.clamp(-1, 1)))
                    k = g if mode == "direct" else g.sign()
                    expected = torch.stack([m + (1 + k) * d, m - (1 + k) * d], dim=1)
                    torch.testing.assert_close(s, expected.flatten(), rtol=0, atol=0)

    def test_strict_bypass_and_mixed_pairs(self):
        _, net, w, _ = reader(torch.float32)
        arbitrary = torch.tensor([1e20, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        w[-1] = torch.nextafter(torch.tensor(0.25), torch.tensor(0.0))
        with (
            patch.object(core, "margin", return_value=arbitrary),
            patch.object(model, "_write", side_effect=AssertionError),
        ):
            for mode in ("learned", "reverse", "direct", "directHard"):
                scores, _, delta, _, gate, before = net.recall(
                    self.ids, self.loc, w, mode
                )
                self.assertTrue(torch.equal(scores, arbitrary))
                self.assertTrue(torch.equal(before, arbitrary))
                self.assertFalse(delta.any())
                self.assertFalse(gate.any())
        # Exercise mixed thresholds without fitting any synthetic examples.
        phi = torch.zeros(4, len(w))
        phi[:, 0] = torch.tensor([0.249, -0.25, 4.0, -2.0])
        w.zero_()
        w[0] = 1
        with patch.object(model, "features", return_value=phi):
            _, _, delta, raw, gate, _ = net.recall(self.ids, self.loc, w, "learned")
        self.assertTrue(torch.equal(raw, phi[:, 0]))
        self.assertEqual(gate.tolist(), [0.0, -0.25, 1.0, -1.0])
        self.assertFalse(delta[:2].any())

    def test_validation_reentry_and_cleanup(self):
        _, net, w, params = reader(torch.float32)
        args = self.ids, self.loc
        expected = net.recall(*args, w, "direct")
        for mode, weight in (
            ("bad", w),
            ("base", w),
            ("rule", w),
            ("direct", w.double()),
            ("directHard", w[:, None]),
            ("learned", None),
            ("reverse", w[:-1]),
            ("learned", w.to_sparse()),
            ("learned", w.to("meta")),
            ("direct", w * torch.nan),
        ):
            with self.assertRaises(ValueError):
                net.recall(*args, weight, mode)
        loc = self.loc.clone()
        loc[0, 2] -= 1
        with self.assertRaises(ValueError):
            net.recall(self.ids, loc, w, "learned")
        with (
            patch.object(
                model, "features", side_effect=lambda _: net.recall(*args, w, "direct")
            ),
            self.assertRaisesRegex(RuntimeError, "Reentrant"),
        ):
            net.recall(*args, w, "learned")
        with (
            patch.object(
                model, "features", return_value=torch.full((4, len(w)), torch.inf)
            ),
            self.assertRaises(ArithmeticError),
        ):
            net.recall(*args, w, "direct")
        for name in (
            "_recall_request",
            "_recall_trace",
            "_marks",
            "_encoded",
            "_audit",
            "_h42",
            "_edit",
            "_equal_rows",
        ):
            self.assertIsNone(getattr(net, name))
        self.assertFalse(net._active)
        torch.testing.assert_close(
            net.recall(*args, w, "direct"), expected, rtol=0, atol=0
        )
        prior = GapPath(net.c, net.w)
        old_args = *args, params, self.shared, ~self.shared, "soft"
        torch.testing.assert_close(
            net.gap_path(*old_args), prior.gap_path(*old_args), rtol=0, atol=0
        )
