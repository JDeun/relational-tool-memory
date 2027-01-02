"""Hand-defined projections and a causal recurrent oracle for REDSTART."""

import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_redstart_kernel as s
import torch
from rtm_repair_memodaydory_model import Dory, recurrent


class Tap(Dory):
    def linear(self, name, x):
        if name == s.P + "out_proj":
            return x
        return super().linear(name, x)


def hand(d=5, f=6, dtype=torch.float64):
    cfg = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "loop_input_mixing": True,
        "n_input_layers": 1,
        "n_output_layers": 0,
        "n_recurrent_layers": 0,
        "layer_types": ["linear_attention"],
        "rms_norm_eps": 1e-5,
        "linear_num_householder": 2,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": d,
        "linear_value_head_dim": f,
    }

    def wave(rows, cols):
        x = torch.arange(1, rows * cols + 1, dtype=dtype).reshape(rows, cols)
        return 0.32 * torch.sin(0.34 * x) + 0.23 * torch.cos(0.42 * x)

    w = {
        "model.embed_tokens.weight": wave(7, 7),
        s.ROOT + "norm.weight": wave(1, 7)[0] + 1,
    }
    for tag, rows in zip("vkqabz", (8 * f, 4 * d, 2 * d, 4, 8, 4 * f), strict=True):
        w[s.P + tag + "_proj.weight"] = wave(rows, 7)
        w[s.P + tag + "_proj.bias"] = wave(1, rows)[0]
    w[s.P + "conv1d.weight"] = wave(8 * f + 6 * d, 3)[:, None, :]
    w[s.P + "norm.weight"] = wave(1, 4 * f)[0] + 1
    w[s.P + "A_log"] = wave(1, 4)[0]
    w[s.P + "dt_bias"] = wave(1, 4)[0] - 0.2
    ids = torch.tensor([[0, 1, 2, 3, 4, 2, 3], [0, 3, 4, 2, 2, 1, 0]])
    masks = torch.tensor(
        [[[0, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 1]]],
        dtype=torch.bool,
    ).repeat(2, 1, 1)
    masks[1] = masks[1, [1, 0, 2]]
    return Tap(cfg, w, backend=recurrent), ids, masks


def reference(x, role, mode):
    """Recompute every prefix from scratch, discarding output-only changes."""
    k = x.k.clone()
    v = x.v.clone()

    def oracle():
        return recurrent(x.q.unsqueeze(-2), k.unsqueeze(-2), v, x.decay.log(), x.beta)

    # x.q is already normalized. Recurrent normalizes it once more.
    mult = (x.q.square().sum(-1, keepdim=True) + 1e-6).sqrt().unsqueeze(-1)
    original = oracle() * mult
    out = original.clone()
    if mode == "removed":
        return out
    for i in range(1, role.size(1)):
        for b in range(role.size(0)):
            z = (original if mode == "output" else out)[b, i - 1, 0]
            idx = 0 if mode == "fixed" else int(z.abs().argmax())
            sign = int(role[b, i])
            if mode != "fixed" and z[idx] < 0:
                sign *= -1
            if mode != "value":
                k[b, i, -1] += 0.5 * sign * x.k[b, i - 1, -1]
            v[b, i, -1, :, idx] += (
                0.5 * sign * (x.v[b, i - 1, -1, :, idx] - x.v[b, i, -1, :, idx])
            )
        out[:, i] = (oracle() * mult)[:, i]
        if mode == "output":
            k = x.k.clone()
            v = x.v.clone()
    return out


class RedstartTest(unittest.TestCase):
    def test_complete_group(self):
        net, ids, masks = hand()
        x = net.w["model.embed_tokens.weight"][ids]
        orig = net.mix(
            net.norm(x) * net.w[s.ROOT + "norm.weight"], s.P, "linear_attention"
        )
        for group in range(2):
            inputs = s.project(net, ids, group, False)
            reads, _, _ = s.matrix(inputs, s.roles(masks) * 0)
            actual, _ = s.features(net, inputs, reads, masks)
            torch.testing.assert_close(
                actual[:, 0, 0],
                orig[..., group * 12 : (group + 1) * 12],
                atol=1e-12,
                rtol=0,
            )

    def test_independent_prefix_oracle(self):
        net, ids, masks = hand()
        signs = s.roles(masks)
        self.assertEqual(signs[0, 0].tolist(), [0, 1, 1, 0, -1, 1, 1])
        self.assertEqual(signs[1, 1].tolist(), [0, 1, 1, 0, -1, -1, -1])
        for small in (False, True):
            x = s.project(net, ids, 1, small)
            reads, _, _ = s.matrix(x, signs, small)
            modes = (
                ["live", "fixed", "value", "removed", "output"] if small else ["live"]
            )
            for j, mode in enumerate(modes):
                for branch in (0, 1):
                    ref = reference(x, signs[:, branch], mode)
                    torch.testing.assert_close(
                        reads[:, branch, j], ref, atol=1e-12, rtol=0
                    )

    def test_compact_projection(self):
        net, ids, _ = hand()
        with patch.object(s.F, "linear", wraps=s.F.linear) as linear:
            inputs = s.project(net, ids, 1, True)
            self.assertEqual(len(linear.call_args_list), 6)
            self.assertTrue(
                all(call.args[0].size(0) == 5 for call in linear.call_args_list)
            )
            self.assertEqual(
                sorted(call.args[1].size(0) for call in linear.call_args_list),
                [1, 2, 4, 4, 8, 8],
            )
        self.assertEqual(inputs.v.shape, (2, 7, 2, 1, 4))
        ix = s.channels(net.c, 1, True)
        self.assertEqual(ix["v"].tolist(), [12, 13, 14, 15, 36, 37, 38, 39])
        self.assertEqual(ix["k"].tolist(), [5, 6, 7, 8, 15, 16, 17, 18])
        self.assertEqual(ix["b"].tolist(), [2, 6])

    def test_ties_controls_and_separator(self):
        net, ids, masks = hand()
        x = s.project(net, ids, 1, True)
        prev = x.q.new_tensor([-0.75, 0.75, 0.0, 0.0]).repeat(2, 2, 4, 1, 1)
        role = s.roles(masks)
        key, val, pick, _ = s.change(x, 1, prev, role[:, :, 1], True)
        self.assertEqual(pick[0, 0].tolist(), [[0, -1], [0, 1], [0, -1], [0, -1]])
        self.assertEqual(pick[0, 1, 0].tolist(), [0, 1])
        torch.testing.assert_close(key[:, 0, 2], s.unit(x.k[:, 1, -1]))
        self.assertTrue(torch.equal(val[:, 0, 2, ..., 1:], x.v[:, 1, -1, ..., 1:]))
        _, _, pick, delta = s.change(x, 3, prev, role[:, :, 3], True)
        self.assertFalse(delta.any())
        self.assertTrue((pick[..., 0] == -1).all())
        self.assertTrue((pick[..., 1] == 0).all())

    def test_no_signal_fails_write_flag(self):
        net, ids, masks = hand()
        net.w[s.P + "conv1d.weight"].zero_()
        values, flags = s.paths(net, ids, masks, 0)
        self.assertFalse(flags["actualWrite"])
        self.assertTrue(flags["commonIntact"])
        self.assertTrue(all(not v.count_nonzero() for v in values.values()))

    def test_paths(self):
        for d, f in ((3, 2), (5, 6)):
            net, ids, masks = hand(d, f, torch.float32)
            values, flags = s.paths(net, ids, masks, 1)
            self.assertEqual(
                set(flags),
                {"foldFeatures", "commonIntact", "foldChoices", "actualWrite"},
            )
            self.assertTrue(all(v is True for v in flags.values()))
            self.assertEqual(
                set(values),
                {"group", "small", "removed", "fold", "fixed", "value", "output"},
            )
            for tag, v in values.items():
                self.assertEqual(
                    v.shape, (2, 2, 3, 2 * f if tag == "group" else min(f, 4))
                )
                self.assertEqual(v.dtype, torch.float64)
            torch.testing.assert_close(
                values["small"], values["fold"], atol=1e-12, rtol=0
            )
            self.assertFalse(torch.equal(values["small"], values["output"]))
            self.assertTrue(
                torch.equal(values["removed"][:, 0], values["removed"][:, 1])
            )


if __name__ == "__main__":
    unittest.main()
