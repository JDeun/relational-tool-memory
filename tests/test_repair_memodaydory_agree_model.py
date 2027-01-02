"""Check signed writes against unshared toy sequences and frozen control formulas."""

import math
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_agree_model import Agree, update
    from rtm_repair_memodaydory_boundwrite_run import apply as bounded
    from rtm_repair_memodaydory_mistake_run import apply as prior
    from rtm_repair_memodaydory_model import Dory, recurrent
    from rtm_repair_memodaydory_routereplay import sample
    from test_repair_memodaydory_compact import toy


def setup(dtype, full_depth=False):
    cfg, weights, maps = toy(dtype)
    if full_depth:
        # Extend the toy suffix with tiny 8-wide blocks to exercise literal layer 42.
        for j in range(9, 44):
            src = 7 if j == 42 else 8
            prefix = f"model.layers.{src}."
            cfg["layer_types"].append(cfg["layer_types"][src])
            cfg["n_output_layers"] += 1
            weights.update(
                {
                    f"model.layers.{j}." + name[len(prefix) :]: value
                    for name, value in weights.items()
                    if name.startswith(prefix)
                }
            )
    net = Agree(cfg, weights)
    if not full_depth:
        net.LAYER = 7
    w, v = maps["rtm"]
    sigma = torch.tensor([0.7], dtype=dtype)
    adapter = (w[:9], v, sigma)
    direct_x = (maps["directX"][0] * 100, torch.ones(1, 1, dtype=dtype), sigma)
    direct_z = (maps["directZ"][0], torch.ones(1, 1, dtype=dtype))
    return net, adapter, direct_x, direct_z


def reference(net, tokens, marks, policy, adapter, readout):
    """Use both full sequences, scalar pair arithmetic and a final pre-norm edit."""
    loc = torch.arange(len(tokens)), marks[:, 0]
    head = net.w["lm_head.weight"][[1, 2]].T

    class Full(Dory):
        def write(self, state):
            out = state.clone()
            out[loc] += self.delta
            return out

        def layer(self, x, j, cond=None):
            out = super().layer(x, j, cond)
            if j == net.LAYER:
                h = out[loc]
                rms = (h.square().mean(1) + self.c["rms_norm_eps"]).sqrt()
                logits = (h / rms[:, None] * self.w["model.norm_f.weight"]) @ head
                probe = logits[:, 0] - logits[:, 1]
                self.delta = torch.empty_like(h)
                self.diag = h.new_empty(len(h), 6)
                for a in range(0, len(h), 2):
                    b = a + 1
                    d = (h[a] - h[b]) / 2
                    size = float(d.norm())
                    cap = 0.05 * min(float(h[a].norm()), float(h[b].norm()))
                    weight = -math.tanh(float(probe[a]) / 2) * math.tanh(
                        float(probe[b]) / 2
                    )
                    if policy == "reverse":
                        weight = -weight
                    if size > cap:
                        d *= cap / size
                    self.delta[a] = weight * d
                    self.delta[b] = -self.delta[a]
                    written = float(self.delta[a].norm())
                    for row in (a, b):
                        self.diag[row] = h.new_tensor(
                            [
                                probe[row],
                                weight,
                                cap,
                                size,
                                written,
                                written / max(cap, 1e-30),
                            ]
                        )
                if not readout:
                    return self.write(out)
            if readout and j >= self.end and j + 1 == len(self.c["layer_types"]):
                return self.write(out)
            return out

    model = Full(net.c, net.w, backend=recurrent)
    x = model.encode(tokens)
    state = x.clone()
    if adapter is not None:
        for i, end in enumerate(marks[:, 0]):
            h = x[i, end]
            u = torch.cat((h / h.norm(), h.new_ones(1)))
            delta = (u @ adapter[0]) @ adapter[1]
            state[i, end] += delta * min(
                1, 0.05 * float(h.norm()) / max(float(delta.norm()), 1e-12)
            )
    after = model.write if readout and model.end == len(net.c["layer_types"]) else None
    logits = model.finish(x, 1, state, after)[loc] @ head
    return logits[:, 0] - logits[:, 1], model.delta, model.diag


@unittest.skipIf(torch is None, "requires torch")
class Agreement(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(core, "YN", (1, 2)))
        self.tokens, self.marks, _ = sample()

    def test_hand_coefficients_clip_then_scale(self):
        k = math.log(3)
        state = torch.tensor(
            [[3, 4], [-3, 4]] * 3 + [[0, 0], [4, 1]], dtype=torch.float64
        )
        probe = state.new_tensor([k, -k, k, k, 0, k, -k, -k])
        delta, diag = update(state, probe, "signed")
        reverse, revdiag = update(state, probe, "reverse")
        torch.testing.assert_close(
            diag[::2, 1], state.new_tensor([0.25, -0.25, 0, -0.25])
        )
        torch.testing.assert_close(
            delta[::2, 0], state.new_tensor([1 / 16, -1 / 16, 0, 0])
        )
        torch.testing.assert_close(diag[::2, 5], state.new_tensor([0.25, 0.25, 0, 0]))
        torch.testing.assert_close(delta[::2], -delta[1::2], rtol=0, atol=0)
        torch.testing.assert_close(delta, -reverse, rtol=0, atol=0)
        revdiag[:, 1].neg_()
        torch.testing.assert_close(diag, revdiag, rtol=0, atol=0)

    def test_single_full_depth_pass(self):
        net, w, _, _ = setup(torch.float64, full_depth=True)
        self.assertEqual(net.LAYER, 42)
        args = self.tokens, self.marks
        with patch.object(net, "layer", wraps=net.layer) as spy:
            result = net.agree(*args, "signed", w)
            self.assertEqual(
                [call.args[1] for call in spy.call_args_list], list(range(44))
            )
        expected = reference(net, *args, "signed", w, False)
        torch.testing.assert_close(result, expected, atol=1e-10, rtol=0)
        self.assertGreater(float(result[1].abs().max()), 0)

    def test_against_unshared_forward_with_and_without_input_adapter(self):
        for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-10)):
            net, w, _, _ = setup(dtype)
            args = self.tokens, self.marks
            for adapter in (None, w):
                for policy in ("signed", "reverse"):
                    for readout in (False, True):
                        with self.subTest(
                            dtype=dtype,
                            adapter=adapter is not None,
                            policy=policy,
                            readout=readout,
                        ):
                            result = net.agree(*args, policy, adapter, readout)
                            expected = reference(net, *args, policy, adapter, readout)
                            torch.testing.assert_close(
                                result, expected, atol=tol, rtol=tol
                            )
                            self.assertTrue((result[2][:, 5] <= 1 + tol).all())
            net.c["layer_types"] = net.c["layer_types"][:6]
            net.c["n_output_layers"] = 0
            net.LAYER = 4
            torch.testing.assert_close(
                net.agree(*args, "signed", w, True),
                reference(net, *args, "signed", w, True),
                atol=tol,
                rtol=tol,
            )

    def test_scalar_and_gated_match_frozen_controls(self):
        net, w, x, z = setup(torch.float32)
        args = self.tokens, self.marks
        base = prior(net, *args, "base", None)
        adapted = bounded(net, *args, "boundedDrop_rtm", w)[0]
        self.assertFalse(torch.equal(base, adapted))
        for policy, params, expected in (
            ("scalar", None, base),
            ("scalar", w, adapted),
            ("scalarX", x, bounded(net, *args, "bounded_directX", x)[0]),
            ("scalarZ", z, prior(net, *args, "ridge_directZ", z)),
        ):
            scores, delta, diag = net.agree(*args, policy, params)
            torch.testing.assert_close(scores, expected, atol=0, rtol=0)
            signed = net.agree(*args, "signed", w if params is w else None)
            torch.testing.assert_close((delta, diag), signed[1:], atol=0, rtol=0)
        for read in (False, True):
            gated = net.agree(*args, "gated", readout=read)
            torch.testing.assert_close(
                gated, net.contrast(*args, net.LAYER, "gated", read), atol=0, rtol=0
            )

    def test_invalid_requests_and_recovery(self):
        net, w, x, z = setup(torch.float64)
        t, m = self.tokens, self.marks
        initial = net.agree(t, m, "signed", w)
        bad = t.clone()
        bad[0, 1] += 1
        for args in (
            (bad, m, "signed"),
            (t, m.int(), "signed"),
            (t[:-1], m[:-1], "signed"),
            (t, m, "unknown"),
            (t, m, "signed", None, 1),
            (t, m, "scalar", w, True),
            (t, m, "scalarX", x, True),
            (t, m, "scalarZ", z, True),
            (t, m, "scalarX"),
            (t, m, "scalarZ", x),
            (t, m, "signed", z),
            (t, m, "scalarX", (*x[:2], -x[2])),
            (t, m, "signed", (w[0] * torch.nan, w[1])),
            (t, m, "signed", (w[0].float(), w[1])),
        ):
            with self.assertRaises(ValueError):
                net.agree(*args)
        with (
            patch.object(
                net,
                "_probe",
                side_effect=[torch.ones(4, dtype=torch.float64), RuntimeError("stop")],
            ),
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            net.agree(t, m, "signed", w, True)
        for k in (
            "_marks",
            "_agreement",
            "_audit",
            "_unedited",
            "_edit",
            "_routing",
            "_encoded",
        ):
            self.assertIsNone(getattr(net, k))
        torch.testing.assert_close(
            net.agree(t, m, "signed", w), initial, rtol=0, atol=0
        )
