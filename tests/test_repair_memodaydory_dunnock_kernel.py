"""DUNNOCK. Hand matrices with two heads and unequal command boundaries."""

import unittest

import rtm_repair_memodaydory_dunnock_kernel as k
import torch
from rtm_repair_memodaydory_model import Dory, parallel, recurrent


def hand(dtype=torch.float64, backend=parallel):
    def t(values):
        return torch.tensor(values, dtype=dtype)

    c = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "loop_input_mixing": True,
        "n_input_layers": 5,
        "n_recurrent_layers": 0,
        "n_output_layers": 0,
        "layer_types": ["linear_attention", "mlp"] * 2 + ["linear_attention"],
        "linear_num_householder": 2,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 2,
        "linear_value_head_dim": 2,
        "rms_norm_eps": 1e-5,
    }
    a = t(
        [
            [0.2, 0.1, 0.3, -0.2],
            [-0.4, 0.1, 0.2, 0.3],
            [0.3, -0.2, -0.1, 0.1],
            [0.1, 0.5, 0.3, 0.1],
        ]
    )
    weights = {"model.embed_tokens.weight": torch.cat((a, -a, a.flip(0)))}
    for i, kind in enumerate(c["layer_types"]):
        layer = f"model.layers.{i}."
        weights[layer + "norm.weight"] = t([1, 0.8, 1.2, 1])
        p = layer + "mixer."
        if kind == "mlp":
            weights[p + "up_proj.weight"] = a
            weights[p + "down_proj.weight"] = a.T
            continue
        weights[p + "v_proj.weight"] = torch.cat((a.T, a))
        weights[p + "k_proj.weight"] = a
        weights[p + "q_proj.weight"] = a.T[:2]
        weights[p + "z_proj.weight"] = a.T
        weights[p + "a_proj.weight"] = a[:2]
        weights[p + "b_proj.weight"] = a
        weights[p + "dt_bias"] = t([0.2, -0.1])
        weights[p + "A_log"] = t([-0.5, -0.6])
        weights[p + "conv1d.weight"] = t([[[0.2, -0.15, 0.8]]] * 14)
        weights[p + "out_proj.weight"] = a
        weights[p + "out_proj.bias"] = t([0.02, 0.2, -0.1, 0.4])
        weights[p + "norm.weight"] = t([1.0, 0.6, 1.1, 0.8])
    ids = torch.tensor([[1, 3, 2, 4, 6, 7, 2, 5, 3, 2], [1, 4, 2, 3, 5, 6, 1, 7, 2, 3]])
    mask = torch.zeros(2, 3, 10, dtype=torch.bool)
    mask[0, 0, 1:3] = True
    mask[0, 1, 5:8] = True
    mask[1, 1, 1:4] = True
    mask[1, 0, 6:8] = True
    mask[:, 2, 8:] = True
    return Dory(c, weights, backend=backend), ids, mask


def setup(dtype=torch.float64, backend=parallel):
    net, ids, mask = hand(dtype, backend)
    x = net.w["model.embed_tokens.weight"][ids]
    weights = mask.to(dtype) / mask.sum(-1, keepdim=True)
    return net, x, k.prepare(net, x, mask, weights)


def explicit(net, x, role, frozen=False):
    """Independent unpooled oracle, no packed or impulse channels."""

    def hook(q, key, v, g, beta):
        original = v.clone()
        edited = v.clone()
        for row, (i, j) in enumerate(((2, 5), (3, 6))):
            s = 1 if row == role else -1
            edited[row, i, -1] += (
                0.5 * s * (original[row, 1, -1] - original[row, i, -1])
            )
        first = net.gdp(q, key, original if frozen else edited, g, beta)
        for row, (i, j) in enumerate(((2, 5), (3, 6))):
            s = 1 if row == role else -1
            z = first[row, j - 1]
            normalized = z / (z.square().sum(-1, keepdim=True) / 2 + 1e-5).sqrt()
            edited[row, j, -1] += (
                0.5
                * (original[row, j, -1] - original[row, i, -1])
                * torch.tanh(s + normalized)
            )
        return net.gdp(q, key, edited, g, beta)

    return Dory(net.c, net.w, backend=hook).layer(x, 0)


class Kernel(unittest.TestCase):
    def test_native_and_direct_match_separate_full_forwards(self):
        for backend in (parallel, recurrent):
            net, x, tape = setup(backend=backend)
            self.assertEqual(tape.locations.first.tolist(), [0, 1])
            self.assertEqual(tape.locations.i.tolist(), [2, 3])
            self.assertEqual(tape.locations.j.tolist(), [5, 6])
            torch.testing.assert_close(tape.h0, net.layer(x, 0), atol=1e-12, rtol=0)
            saved = tape.inputs.v.clone()
            paths, actual, error = k.capture_paths(net, tape)
            self.assertTrue(actual.common and actual.exact)
            self.assertTrue(torch.equal(saved, tape.inputs.v))
            self.assertLess(error[..., 0].max(), 1e-12)
            for role in (0, 1):
                direct = torch.bmm(tape.weights, explicit(net, x, role))
                fixed = torch.bmm(tape.weights, explicit(net, x, role, True))
                for key in ("native", "folded"):
                    torch.testing.assert_close(
                        paths[key][:, role], direct, rtol=0, atol=1e-12
                    )
                torch.testing.assert_close(
                    paths["frozen"][:, role], fixed, rtol=0, atol=1e-12
                )
                self.assertGreater(float((fixed - direct).abs().max()), 1e-10)

    def test_immediate_excludes_propagating_and_cross_terms(self):
        net, x, tape = setup()
        data = tape.inputs
        for role in (0, 1):
            _, _, _, late = k.direct(data, tape.locations, role)
            expected = data.base.clone()
            frozen = explicit(net, x, role, True)
            for row, (i, j) in enumerate(((2, 5), (3, 6))):
                sign = 1 if row == role else -1
                a, b, c = (data.v[row, pos, -1] for pos in (1, i, j))
                z = data.base[row, j - 1]
                update = (
                    0.5
                    * (c - b)
                    * torch.tanh(
                        sign + z / (z.square().mean(-1, keepdim=True) + 1e-5).sqrt()
                    )
                )
                expected[row, i] += (
                    data.impulses[row, i, :, 0, None] * (a - b) * sign / 2
                )
                expected[row, j] += data.impulses[row, j, :, 1, None] * update
            torch.testing.assert_close(late, expected, rtol=0, atol=1e-13)
            self.assertFalse(
                torch.equal(k.pool(net, tape, late), torch.bmm(tape.weights, frozen))
            )

    def test_no_access_to_impulses_by_native(self):
        net, _, tape = setup()
        data = tape.inputs
        broken = data._replace(impulses=data.impulses * 0, base=data.base + 3)
        reference = k.actual(net.gdp, data, tape.locations)
        candidate = k.actual(net.gdp, broken, tape.locations)
        self.assertTrue(torch.equal(reference.read, candidate.read))
        self.assertTrue(torch.equal(reference.z, candidate.z))

    def test_fp32(self):
        net, x, tape = setup(torch.float32)
        paths, real, errors = k.capture_paths(net, tape)
        self.assertTrue(real.common and real.exact)
        self.assertEqual(errors.shape, (2, 2, 3, 2))
        self.assertTrue((errors[..., 0] <= 1e-5 + 1e-4 * errors[..., 1]).all())
        ref = torch.bmm(tape.weights, explicit(net, x, 1))
        torch.testing.assert_close(paths["native"][:, 1], ref, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
