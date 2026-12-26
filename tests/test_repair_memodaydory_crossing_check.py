"""Synthetic Dory reads checking the independent full-row crossing oracle."""

import math
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_crossing_check as oracle
    from test_repair_memodaydory_isolate_model import batch
    from test_repair_memodaydory_suffix_model import readers


@unittest.skipIf(torch is None, "requires torch")
class CrossingOracle(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.ids, self.loc = batch()
        self.shared = torch.tensor([True, False, False, True])
        self.pos = torch.arange(8), self.loc[:, 0]

    def staged(self):
        first = torch.tensor(
            [0.6, 0.1, -0.6, -0.1, 0.2, -0.1, 0.05, 0.15], dtype=torch.float64
        )
        second = first.new_tensor([0.0, 0.0, 0.0, 0.0, 0.4, -0.01, 0.0, 0.0])

        def states(values):
            result = values.new_zeros(8, 8)
            result[:, 0] = values
            result[:, 1] = (1 - values.square()).sqrt()
            return result

        snapshots = {42: states(first), 46: states(second)}
        layer = oracle.Dory.layer

        def controlled(net, x, j, cond=None):
            out = layer(net, x, j, cond)
            self.assertEqual(len(out), 8)
            if j in snapshots:
                out[self.pos] = snapshots[j]
            return out

        self.enterContext(patch.object(oracle.Dory, "layer", controlled))
        return snapshots

    def args(self, end, gate):
        toy, _, weight = readers(torch.float64, end)
        weight.zero_()
        weight[-1] = gate
        theta = weight.new_zeros(9)
        theta[0] = 1.0
        return toy.c, toy.w, self.ids, self.loc, self.shared, weight, theta

    def test_prewrite_transfer_and_direct_final_shift(self):
        snapshots = self.staged()
        args = self.args(48, 0.5)
        plain = oracle.forward(*args, "plain")
        learned = oracle.forward(*args, "learned")
        reverse = oracle.forward(*args, "reverse")
        direct = oracle.forward(*args, "direct")
        off = oracle.forward(*args, "off")
        torch.testing.assert_close(off, plain, atol=0, rtol=0)
        for output in (learned, reverse, direct, plain):
            bits, exits, sent, used, gate, delta, shadow, shift, signal, before = output
            self.assertTrue(torch.equal(before, snapshots[42]))
            self.assertEqual(exits.tolist(), [42, 42, 42, 42, 46, 46, 51, 51])
            self.assertEqual(sent.nonzero().flatten().tolist(), [1, 3, 5])
            self.assertEqual(bits[:6].tolist(), [True, False, False, True, True, False])
            torch.testing.assert_close(used[:4], snapshots[42][:4, 0])
            self.assertTrue((gate == 0.5).all())
            self.assertFalse(delta[:4].any() or shift[:4].any() or signal[:4].any())
            self.assertFalse(shadow.any())
            torch.testing.assert_close(used[4:6], signal[4:6])
        self.assertFalse(plain[5].any() or direct[5].any())
        self.assertTrue(torch.equal(learned[5], -reverse[5]))
        self.assertFalse(learned[5][:, 1:].any())
        polarity = args[-1].new_tensor([1, -1, -1, 1])
        torch.testing.assert_close(learned[5][4:, 0], 0.025 * polarity)
        torch.testing.assert_close(direct[7][4:], 0.2 * polarity)
        torch.testing.assert_close(direct[8], plain[8] + direct[7])
        torch.testing.assert_close(direct[3][6:], plain[3][6:] + direct[7][6:])

    def test_negative_gate_uses_same_polarity_and_transfer(self):
        self.staged()
        args = self.args(6, -1.25)
        bits, _, sent, _, g, delta, *_ = oracle.forward(*args, "learned")
        self.assertTrue((g == -1).all())
        self.assertTrue(torch.equal(bits[sent], bits[torch.arange(8)[sent] ^ 1]))
        torch.testing.assert_close(delta[4:, 0], g.new_full((4,), 0.05))

    def test_rule_applies_only_to_pending_rows(self):
        snapshots = self.staged()
        args = self.args(6, 0.249)
        plain = oracle.forward(*args, "plain")
        off = oracle.forward(*args, "off")
        self.assertFalse(plain[2].any() or plain[4].any() or off[5].any())
        self.assertEqual(plain[1].tolist(), [42, 51, 42, 51, 46, 51, 51, 51])
        h = snapshots[42]
        cfg, weights = args[:2]
        rms = (h.square().mean(1) + cfg["rms_norm_eps"]).sqrt()
        head = weights["lm_head.weight"]
        logits = (h / rms[:, None] * weights["model.norm_f.weight"]) @ head[[1, 2]].T
        probe = logits[:, 0] - logits[:, 1]
        for i, row in enumerate(plain[5]):
            if i in (0, 2):
                self.assertFalse(row.any())
                continue
            other = i ^ 1
            gap = abs(float(probe[i] - probe[other]))
            sign = -1 if self.shared[i // 2] else gap / (gap + math.log(3))
            diff = (h[i] - h[other]) / 2
            torch.testing.assert_close(row, diff * min(1, 0.05 / diff.norm()) * sign)
        self.assertTrue(plain[5][1].any())
        for mode in ("learned", "reverse", "direct", "bypass", "zero"):
            torch.testing.assert_close(oracle.forward(*args, mode), plain)

    def test_bypass_transports_only_the_residual(self):
        snapshots = self.staged()
        for end in (42, 43, 46, 47, 48):
            with self.subTest(end=end):
                args = self.args(end, 0.5)
                net = oracle.Dory(*args[:2], backend=oracle.recurrent)
                plain = oracle.forward(*args, "plain")
                learned = oracle.forward(*args, "learned")
                output = oracle.forward(*args, "bypass")
                _, _, _, used, _, actual, shadow, shift, signal, _ = output
                self.assertFalse(actual.any() or shift.any())
                torch.testing.assert_close(shadow, learned[5])
                transported = shadow
                if 42 < end <= 46:
                    original = net.encode(self.ids)
                    projected = net.linear("model.state_update.proj", 2 * original)
                    alpha = net.w["model.state_update.base_alpha_raw"]
                    step = projected[self.pos].sigmoid() * torch.log1p(alpha.exp())
                    exit_gate = net.linear(
                        "model.loop_seam.exit_gate", net.conditions(1)[0]
                    )
                    transported = shadow * step * (1 + exit_gate)
                observed = snapshots[46] + transported
                expected = observed[:, 0] / observed.norm(dim=1)
                torch.testing.assert_close(
                    signal[4:], expected[4:], atol=1e-13, rtol=1e-13
                )
                self.assertFalse(signal[:4].any())
                self.assertTrue((output[1][6:] == 51).all())
                torch.testing.assert_close(used[6:], plain[3][6:], atol=0, rtol=0)

    def test_no_relation_reproduces_full_rule_when_all_weak(self):
        for dtype, tol in ((torch.float32, 2e-5), (torch.float64, 1e-12)):
            toy, _, w = readers(dtype, 45)
            expected = toy.recall(self.ids, self.loc, self.shared, "rule")
            result = oracle.forward(
                toy.c, toy.w, self.ids, self.loc, self.shared, w, w.new_zeros(9), "zero"
            )
            self.assertTrue((result[1] == 51).all())
            self.assertFalse(result[2].any() or result[4].any())
            for actual, ref in (
                (result[3], expected[0]),
                (result[5], expected[2]),
                (result[9], expected[1]),
            ):
                torch.testing.assert_close(actual, ref, rtol=tol, atol=tol)

    def test_validation_and_inclusive_cutoffs(self):
        args = list(self.args(43, 0.25))
        args[-1].zero_()
        args[-1][-1] = -0.25
        result = oracle.forward(*args, "learned")
        self.assertTrue((result[1] == 42).all())
        self.assertTrue((result[4] == 0.25).all())
        self.assertFalse(result[0].any() or result[5].any() or result[8].any())
        for i, bad in (
            (2, self.ids[:7]),
            (3, self.loc.int()),
            (4, self.shared[:3]),
            (4, self.shared.float()),
            (5, args[5] * torch.nan),
            (6, args[6][:-1]),
        ):
            corrupted = args.copy()
            corrupted[i] = bad
            with self.assertRaises(ValueError):
                oracle.forward(*corrupted, "learned")
        with self.assertRaises(ValueError):
            oracle.forward(*args, "legacy")
        with self.assertRaises(ValueError):
            oracle.forward(*args, "plain", (1, 1))
