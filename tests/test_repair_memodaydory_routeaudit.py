"""Full-sequence route checks with miniature random Dory weights only."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_model import Dory, recurrent
    from rtm_repair_memodaydory_routeaudit import run
    from test_repair_memodaydory_compact import toy


@unittest.skipIf(torch is None, "requires torch")
class RouteAudit(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.tokens = torch.tensor(
            [
                [1, 2, 3, 4, 5, 6, 7, 8, 9],
                [1, 2, 3, 4, 5, 6, 7, 8, 9],
                [1, 5, 4, 7, 12, 8, 10, 0, 0],
            ]
        )
        self.spans = torch.tensor(
            [[[1, 2], [4, 5]], [[4, 5], [1, 2]], [[1, 2], [3, 3]]]
        )
        self.marks = torch.tensor([[8, 2, 5], [8, 5, 2], [6, 2, 3]])
        self.pos = core.positions(self.marks)

    def test_restore_swap_and_direct_after_each_block(self):
        for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-10)):
            cfg, weights, _ = toy(dtype)
            model = Dory(cfg, weights, backend=recurrent)
            clean = model.finish(model.encode(self.tokens), 1)
            expected = core.margin(model, clean, self.pos)
            for layer in (1, 4, 7):
                with self.subTest(dtype=dtype, layer=layer):
                    args = cfg, weights, self.tokens, self.marks, self.spans, layer
                    scores, mass, delta = run(*args, "target")
                    delayed, same_mass, same_delta = run(*args, "target", direct=True)
                    reverse, _, opposite = run(*args, "other")
                    restored, _, zero = run(*args, "unchanged")
                    self.assertEqual(mass.shape, (3, 4, 2))
                    self.assertEqual(delta.shape, (3, 8))
                    self.assertTrue(torch.equal(mass, same_mass))
                    self.assertTrue(torch.equal(delta, same_delta))
                    self.assertTrue(torch.equal(restored, expected))
                    self.assertTrue(torch.equal(zero, torch.zeros_like(delta)))
                    self.assertGreater(float((scores - expected).abs().max()), tol)
                    self.assertGreater(float((delayed - scores).abs().max()), tol)
                    torch.testing.assert_close(
                        mass[0], mass[1].flip(-1), atol=tol, rtol=0
                    )
                    torch.testing.assert_close(delta[0], opposite[1], atol=tol, rtol=0)
                    torch.testing.assert_close(scores[0], reverse[1], atol=tol, rtol=0)

    def test_uniform_attention_gating_cap_and_pre_norm_control(self):
        cfg, w, _ = toy(torch.float64)
        name = "model.layers.4."
        mix = name + "mixer."
        w[mix + "q_proj.weight"].zero_()
        w[mix + "v_proj.weight"] *= 30
        w[mix + "o_proj.bias"] = torch.linspace(0, 0.1, 8, dtype=torch.float64)
        gate = name + "loop_conditioning.gate_head."
        w[gate + "weight"].zero_()
        w[gate + "bias"] = torch.linspace(-1, 1, 8, dtype=torch.float64)

        class Baseline(Dory):
            def layer(self, x, j, cond=None):
                out = super().layer(x, j, cond)
                if j == 4:
                    self.original = out
                if j == 8:
                    self.final = out
                return out

            def mix(self, x, path, kind):
                if path == mix:
                    self.values = self.linear(mix + "v_proj", x).reshape(3, 9, 2, 2)
                return super().mix(x, path, kind)

        base = Baseline(cfg, w, backend=recurrent)
        base.finish(base.encode(self.tokens), 1)
        args = cfg, w, self.tokens, self.marks, self.spans, 4
        actual, mass, delta = run(*args, "target", direct=True)
        expected = []
        cap = 0.05 * base.original[self.pos[:2]].norm(dim=-1)
        for row, ((a, b), (c, d)) in enumerate(self.spans.tolist()):
            selected = base.values[row, a : b + 1].mean(0)
            remaining = base.values[row, c : d + 1].mean(0)
            probability = (d - c + 1) / (1 + int(self.marks[row, 0]))
            self.assertAlmostEqual(float(mass[row, 0, 1]), probability)
            change = probability * (selected - remaining).repeat_interleave(2, 0)
            projected = w[mix + "o_proj.weight"] @ change.flatten()
            full = projected * (1 + w[gate + "bias"])
            expected.append(full * min(1.0, cap[row] / full.norm()))
        expected = torch.stack(expected)
        torch.testing.assert_close(delta, expected, atol=1e-10, rtol=0)
        self.assertTrue((delta[:, 0] == 0).all())
        self.assertTrue(torch.isclose(delta.norm(dim=1), cap).any())
        final = base.final[self.pos[:2]] + expected
        logits = base.linear("lm_head", base.norm(final) * w["model.norm_f.weight"])
        torch.testing.assert_close(
            actual, logits[:, 1] - logits[:, 2], atol=1e-10, rtol=0
        )

    def test_only_last_real_token_is_edited(self):
        cfg, weights, _ = toy(torch.float64)
        original = Dory.layer
        observed = []

        def track(model, x, j, cond=None):
            if j == 5:
                observed.append(x.clone())
            return original(model, x, j, cond)

        args = cfg, weights, self.tokens, self.marks, self.spans, 4, "balanced"
        with patch.object(Dory, "layer", track):
            run(*args, direct=True)
            _, _, delta = run(*args)
        self.assertEqual(len(observed), 2)
        target = observed[0].clone()
        target[self.pos[:2]] += delta
        self.assertTrue(torch.equal(observed[1], target))

    def test_invalid_layer_and_report_boundary(self):
        cfg, weights, _ = toy(torch.float64)
        args = cfg, weights, self.tokens, self.marks
        for layer in (-1, 0, 5, 9):
            with self.assertRaises(ValueError):
                run(*args, self.spans, layer, "target")
        self.spans[2, 1, 1] = 6
        with self.assertRaises(ValueError):
            run(*args, self.spans, 7, "other")
