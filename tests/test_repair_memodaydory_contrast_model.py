"""Synthetic paired contrast checks against unshared, full-sequence Dory."""

import math
import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_contrast_model import Contrast, amplify, correction
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_pair import apply
from rtm_repair_memodaydory_routereplay import sample
from test_repair_memodaydory_compact import toy


@torch.no_grad()
def reference(cfg, w, tokens, marks, layer, policy, direct):
    """Process complete sequences and compute each pair's clipped write separately."""
    rows = torch.arange(len(tokens))
    last = marks[:, 0]
    head = w["lm_head.weight"][[1, 2]].T
    depth = len(cfg["layer_types"])

    class Full(Dory):
        def intervene(self, state):
            result = state.clone()
            result[rows, last] += self.delta
            return result

        def layer(self, x, j, cond=None):
            state = super().layer(x, j, cond)
            if j == layer:
                h = state[rows, last]
                rms = (h.square().sum(1) / h.shape[1] + cfg["rms_norm_eps"]).sqrt()
                logits = (h / rms[:, None] * w["model.norm_f.weight"]) @ head
                probe = logits[:, 0] - logits[:, 1]
                self.delta = torch.empty_like(h)
                self.diag = h.new_empty(len(h), 6)
                for a in range(0, len(h), 2):
                    b = a + 1
                    d = (h[a] - h[b]) / 2
                    size = float(d.norm())
                    cap = 0.05 * min(float(h[a].norm()), float(h[b].norm()))
                    gap = abs(float(probe[a]) - float(probe[b]))
                    gate = 1 if policy == "always" else gap / (gap + math.log(3))
                    if size > cap:
                        d = d * (cap / size)
                    self.delta[a] = d * (-gate if policy == "reverse" else gate)
                    self.delta[b] = -self.delta[a]
                    written = float(self.delta[a].norm())
                    frac = written / max(cap, 1e-30)
                    for i in (a, b):
                        self.diag[i] = h.new_tensor(
                            [probe[i], gate, cap, size, written, frac]
                        )
                if not direct:
                    return self.intervene(state)
            if direct and j == depth - 1 and j >= self.end:
                return self.intervene(state)
            return state

    model = Full(cfg, w, backend=recurrent)
    after = model.intervene if direct and model.end == depth else None
    out = model.finish(model.encode(tokens), 1, after=after)
    final = out[rows, last] @ head
    return final[:, 0] - final[:, 1], model.delta, model.diag


class ContrastModel(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.tokens, self.marks, _ = sample()

    def base(self, net):
        ids = net.prepare(self.tokens, self.marks)
        return apply(net, ids, self.marks, "base", None)

    def test_full_sequence_reference(self):
        for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-10)):
            cfg, w, _ = toy(dtype)
            net = Contrast(cfg, w, chunk=2)
            prior = self.base(net)
            for layer in (1, 4, 7):
                for policy in ("gated", "always", "reverse"):
                    for direct in (False, True):
                        with self.subTest(
                            dtype=dtype, layer=layer, policy=policy, direct=direct
                        ):
                            args = self.tokens, self.marks, layer, policy, direct
                            result = net.contrast(*args)
                            expected = reference(cfg, w, *args)
                            for got, want in zip(result, expected, strict=True):
                                torch.testing.assert_close(
                                    got, want, atol=tol, rtol=tol
                                )
                            _, delta, diag = result
                            torch.testing.assert_close(
                                delta[::2], -delta[1::2], rtol=0, atol=0
                            )
                            self.assertTrue((diag[:, 5] <= 1 + tol).all())
                            self.assertIsNone(net._marks)
                            torch.testing.assert_close(
                                self.base(net), prior, rtol=0, atol=0
                            )

    def test_amplify_hand_margins(self):
        k = math.log(3)
        for dtype in (torch.float32, torch.float64):
            values = torch.tensor([0, k, -1, -1, k, -k], dtype=dtype)
            scores = values.clone()
            expected = values.new_tensor(
                [-k / 4, 5 * k / 4, -1, -1, 5 * k / 3, -5 * k / 3]
            )
            out = amplify(scores)
            torch.testing.assert_close(out, expected)
            torch.testing.assert_close(scores, values)
            torch.testing.assert_close(
                out.reshape(-1, 2).sum(1), values.reshape(-1, 2).sum(1)
            )

    def test_last_layer_equivalence_and_reversal(self):
        cfg, w, _ = toy(torch.float64)
        cfg["layer_types"] = cfg["layer_types"][:8]
        cfg["n_output_layers"] = 2
        net = Contrast(cfg, w, chunk=2)
        args = self.tokens, self.marks, 7
        inside = net.contrast(*args, "gated")
        direct = net.contrast(*args, "gated", True)
        reverse = net.contrast(*args, "reverse")
        self.assertGreater(float(inside[1].abs().max()), 0)
        for x, y in zip(inside, direct, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=1e-12)
        torch.testing.assert_close(inside[1], -reverse[1], rtol=0, atol=0)
        torch.testing.assert_close(inside[2], reverse[2], rtol=0, atol=0)

    def test_clipping_before_gate_zero_state_and_matching_states(self):
        k = math.log(3)
        state = torch.tensor(
            [[3, 4], [-3, 4], [10, 0], [9.8, 0], [0, 0], [7, 0], [1, 1], [1, 1]],
            dtype=torch.float64,
        )
        probe = state.new_tensor([0, k, k, -k, k, 0, 0, 0])
        delta, diag = correction(state, probe, "gated")
        torch.testing.assert_close(
            delta[:, 0], state.new_tensor([1 / 8, -1 / 8, 1 / 15, -1 / 15, 0, 0, 0, 0])
        )
        torch.testing.assert_close(delta[:, 1], torch.zeros_like(probe))
        torch.testing.assert_close(
            diag[::2, 2], state.new_tensor([0.25, 0.49, 0, math.sqrt(2) / 20])
        )
        torch.testing.assert_close(diag[::2, 3], state.new_tensor([3, 0.1, 3.5, 0]))
        torch.testing.assert_close(
            diag[::2, 5], state.new_tensor([0.5, 1 / 7.35, 0, 0])
        )

    def test_unshared_tail_after_loop_without_output_layers(self):
        cfg, w, _ = toy(torch.float64)
        cfg["layer_types"] = cfg["layer_types"][:6]
        cfg["n_output_layers"] = 0
        net = Contrast(cfg, w, chunk=2)
        args = self.tokens, self.marks, 4, "gated", True
        for got, want in zip(
            net.contrast(*args), reference(cfg, w, *args), strict=True
        ):
            torch.testing.assert_close(got, want, rtol=0, atol=1e-10)

    def test_equal_probes_disable_gated_but_not_always(self):
        cfg, w, _ = toy(torch.float64)
        w["lm_head.weight"][2].copy_(w["lm_head.weight"][1])
        net = Contrast(cfg, w, chunk=2)
        args = self.tokens, self.marks, 4
        _, delta, diag = net.contrast(*args, "gated")
        self.assertEqual(int(torch.count_nonzero(diag[:, :2])), 0)
        self.assertEqual(int(torch.count_nonzero(delta)), 0)
        _, always, diag = net.contrast(*args, "always")
        self.assertGreater(float(always.abs().max()), 0)
        torch.testing.assert_close(diag[:, 1], torch.ones_like(diag[:, 1]))

    def test_cleanup_after_error(self):
        cfg, w, _ = toy(torch.float64)
        net = Contrast(cfg, w, chunk=2)
        args = self.tokens, self.marks, 4, "gated"
        first = net.contrast(*args)
        # Stop after both capture and tail have been recorded.
        with (
            patch.object(
                net,
                "_probe",
                side_effect=[
                    torch.ones(4, dtype=torch.float64),
                    RuntimeError("mock stop"),
                ],
            ),
            self.assertRaisesRegex(RuntimeError, "mock stop"),
        ):
            net.contrast(*args, True)
        for field in ("_marks", "_edit", "_audit", "_unedited"):
            self.assertIsNone(getattr(net, field))
        for actual, expected in zip(net.contrast(*args), first, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_reject_incomplete_or_ambiguous_pairs(self):
        cfg, w, _ = toy(torch.float64)
        net = Contrast(cfg, w, chunk=2)
        bad = self.tokens.clone()
        bad[0, 1] += 1
        reversed_marks = self.marks.clone()
        reversed_marks[0] = reversed_marks[1]
        for t, m in (
            (bad, self.marks),
            (self.tokens, reversed_marks),
            (self.tokens[:-1], self.marks[:-1]),
        ):
            with self.assertRaises(ValueError):
                net.contrast(t, m, 4, "gated")
            self.assertIsNone(net._edit)
            self.assertIsNone(net._marks)
        for invalid in (
            torch.zeros(3),
            torch.ones(2, 1),
            torch.tensor([0.0, torch.nan]),
        ):
            with self.assertRaises(ValueError):
                amplify(invalid)


if __name__ == "__main__":
    unittest.main()
