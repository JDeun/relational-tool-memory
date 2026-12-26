"""Isolated toy reports, matched source pairs and independent full-sequence reads."""

import math
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_isolate_model import Isolate
    from rtm_repair_memodaydory_model import Dory, recurrent
    from rtm_repair_memodaydory_routereplay import sample
    from test_repair_memodaydory_agree_model import setup


def model(dtype, full=False):
    small, w, bounded, z = setup(dtype, full_depth=full)
    net = Isolate(small.c, small.w)
    net.LAYER = small.LAYER
    params = dict.fromkeys(
        ("memory", "gated", "reverse", "readout", "scalar", "signed"), w
    )
    params.update(
        base=None,
        plain=None,
        directX=(bounded[0] / 100, bounded[1]),
        directZ=z,
        boundedX=bounded,
    )
    return net, params


def batch():
    reports = (
        [1, 3, 2, 4],
        [1, 3, 2, 5, 7, 8],
        [1, 9, 3],
        [1, 9, 3],
        [1, 8, 7, 4, 6, 2],
        [1, 8, 7],
        [1, 3, 5],
        [1, 2, 4, 6],
    )
    tokens = torch.zeros(8, 12, dtype=torch.long)
    marks = torch.empty(8, 3, dtype=torch.long)
    for i, r in enumerate(reports):
        seq = [*r, 12, 14 + i // 2, 11]
        tokens[i, : len(seq)] = torch.tensor(seq)
        marks[i] = torch.tensor([len(seq) - 1, len(r) - 1, len(r) - 1])
    return tokens, marks


def reference(net, t, m, policy, w):
    """No sharing. Compute pair updates and all direct features one row at a time."""
    rows = torch.arange(8)
    ends = m[:, 0]
    head = net.w["lm_head.weight"][[1, 2]].T
    probed = policy in ("gated", "reverse", "readout", "scalar", "signed", "plain")

    class Full(Dory):
        delta = diag = None

        def layer(self, x, j, cond=None):
            out = super().layer(x, j, cond)
            if j == net.LAYER and probed:
                h = out[rows, ends]
                rms = (h.square().mean(1) + self.c["rms_norm_eps"]).sqrt()
                logits = (h / rms[:, None] * self.w["model.norm_f.weight"]) @ head
                probe = logits[:, 0] - logits[:, 1]
                self.delta = torch.empty_like(h)
                self.diag = h.new_empty(8, 6)
                for a in range(0, 8, 2):
                    b = a + 1
                    diff = (h[a] - h[b]) / 2
                    length = float(diff.norm())
                    cap = 0.05 * min(float(h[a].norm()), float(h[b].norm()))
                    if length > cap:
                        diff = diff * (cap / length)
                    p, q = float(probe[a]), float(probe[b])
                    if policy == "signed":
                        coef = -math.tanh(p / 2) * math.tanh(q / 2)
                    else:
                        coef = abs(p - q) / (abs(p - q) + math.log(3))
                    self.delta[a] = diff * (-coef if policy == "reverse" else coef)
                    self.delta[b] = -self.delta[a]
                    written = float(self.delta[a].norm())
                    for i in (a, b):
                        self.diag[i] = h.new_tensor(
                            [
                                probe[i],
                                coef,
                                cap,
                                length,
                                written,
                                written / max(cap, 1e-30),
                            ]
                        )
                if policy not in ("readout", "scalar"):
                    out[rows, ends] += self.delta
            if policy == "readout" and j + 1 == len(self.c["layer_types"]):
                out[rows, ends] += self.delta
            return out

    full = Full(net.c, net.w, backend=recurrent)
    x = full.encode(t)
    state = x.clone()
    if policy in ("memory", "gated", "reverse", "readout", "scalar", "signed"):
        for i in range(8):
            h = x[i, ends[i]]
            feat = torch.cat((h / h.norm(), h.new_ones(1)))
            step = (feat @ w[0]) @ w[1]
            state[i, ends[i]] += step * min(
                1, 0.05 * float(h.norm()) / max(1e-12, float(step.norm()))
            )
    z = full.finish(x, 1, state)
    logits = z[rows, ends] @ head
    scores = logits[:, 0] - logits[:, 1]
    if policy in ("directX", "directZ", "boundedX"):
        source = z if policy == "directZ" else x
        for i in range(8):
            peer = i - 1 if i % 2 else i + 1
            h = source[i, ends[i]]
            diff = source[i, m[i, 1]] - source[peer, m[peer, 1]]
            feat = torch.cat(
                (h / h.norm(), diff / max(1e-12, float(diff.norm())), h.new_ones(1))
            )
            change = float(feat @ w[0][:, 0])
            if policy == "boundedX":
                limit = 0.05 * float(w[2].item()) * float(x[i, ends[i]].norm())
                change = min(limit, max(-limit, change))
            scores[i] += change
    return scores, full.delta, full.diag


@unittest.skipIf(torch is None, "requires torch")
class IsolatedReports(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.t, self.m = batch()

    def test_unshared_full_sequence_all_eleven_paths(self):
        for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-10)):
            net, params = model(dtype)
            for policy, w in params.items():
                with self.subTest(dtype=dtype, policy=policy):
                    got = net.isolate(self.t, self.m, policy, w)
                    expected = reference(net, self.t, self.m, policy, w)
                    torch.testing.assert_close(got, expected, atol=tol, rtol=tol)
                    self.assertIsNone(net._marks)
                    self.assertIsNone(net._audit)

    def test_single_pass_at_layer_42(self):
        net, params = model(torch.float64, True)
        with (
            patch.object(net, "prepare", wraps=net.prepare) as prep,
            patch.object(net, "encode", wraps=net.encode) as encode,
            patch.object(net, "finish", wraps=net.finish) as finish,
            patch.object(net, "layer", wraps=net.layer) as layer,
        ):
            out = net.isolate(self.t, self.m, "gated", params["gated"])
        prep.assert_called_once()
        encode.assert_called_once()
        finish.assert_called_once()
        self.assertEqual(
            [call.args[1] for call in layer.call_args_list], list(range(44))
        )
        self.assertLess(net.n_unique, net.n_valid)
        self.assertEqual(net.LAYER, 42)
        torch.testing.assert_close(
            out,
            reference(net, self.t, self.m, "gated", params["gated"]),
            atol=1e-10,
            rtol=0,
        )

    def test_shared_probe_and_reversal(self):
        net, params = model(torch.float64)

        def run(policy):
            return net.isolate(self.t, self.m, policy, params[policy])

        _, delta, diag = run("gated")
        self.assertGreater(float(delta.abs().max()), 0)
        self.assertEqual(int(delta[2:4].count_nonzero()), 0)
        self.assertTrue((diag[:, 1] >= 0).all())
        self.assertTrue((diag[:, 5] <= 1.00001).all())
        torch.testing.assert_close(delta[::2], -delta[1::2], rtol=0, atol=0)
        torch.testing.assert_close(run("reverse")[1:], (-delta, diag), rtol=0, atol=0)
        torch.testing.assert_close(run("readout")[1:], (delta, diag), rtol=0, atol=0)
        torch.testing.assert_close(
            run("scalar"), (run("memory")[0], delta, diag), rtol=0, atol=0
        )

    def test_swap_and_reorder_pairs_and_no_unrelated_leakage(self):
        net, params = model(torch.float64)
        order = torch.tensor([3, 2, 0, 1, 7, 6, 4, 5])
        changed = self.t.clone()
        changed[1, 2] = 19
        before = self.t.clone(), self.m.clone()
        for policy, w in params.items():
            with self.subTest(policy=policy):
                initial = net.isolate(self.t, self.m, policy, w)
                swapped = net.isolate(self.t[order], self.m[order], policy, w)
                edited = net.isolate(changed, self.m, policy, w)
                for original, other, modified in zip(
                    initial, swapped, edited, strict=True
                ):
                    if original is not None:
                        torch.testing.assert_close(
                            original[order], other, rtol=0, atol=1e-12
                        )
                        torch.testing.assert_close(
                            original[2:], modified[2:], rtol=0, atol=1e-12
                        )
                if policy in ("memory", "base", "scalar"):
                    torch.testing.assert_close(
                        initial[0][0], edited[0][0], rtol=0, atol=1e-12
                    )
                torch.testing.assert_close(
                    net.isolate(self.t, self.m, policy, w), initial, rtol=0, atol=0
                )
        torch.testing.assert_close((self.t, self.m), before, rtol=0, atol=0)

    def test_input_guards_cleanup_and_original_interfaces(self):
        net, params = model(torch.float64)
        tok, marks, spans = sample()
        original = net.agree(tok, marks, "signed")
        w = params["memory"]
        bad = self.m.clone()
        bad[2, 2] -= 1
        for t, m, policy, p in (
            (self.t, bad, "memory", w),
            (self.t, self.m.int(), "base", None),
            (self.t[:-2], self.m[:-2], "base", None),
            (self.t, self.m, "memory", None),
            (self.t, self.m, "base", w),
            (self.t, self.m, "plain", w),
            (self.t, self.m, "directX", w),
            (self.t, self.m, "boundedX", params["directX"]),
            (self.t, self.m, "other", None),
        ):
            with self.assertRaises(ValueError):
                net.isolate(t, m, policy, p)
        with (
            patch.object(
                net,
                "_probe",
                side_effect=[torch.ones(8, dtype=torch.float64), RuntimeError("stop")],
            ),
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            net.isolate(self.t, self.m, "readout", w)
        for field in (
            "_marks",
            "_encoded",
            "_audit",
            "_agreement",
            "_edit",
            "_routing",
            "_unedited",
        ):
            self.assertIsNone(getattr(net, field))
        net.contrast(tok, marks, 7, "gated")
        net.route(tok, marks, spans, 7, "target")
        torch.testing.assert_close(
            net.agree(tok, marks, "signed"), original, atol=0, rtol=0
        )
