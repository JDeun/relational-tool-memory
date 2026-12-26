"""Handwritten COVE fixtures. No generator, labels, checkpoint or network."""

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_cove_capture as cove
    import rtm_repair_memodaydory_model as reference
    from torch.nn import functional as F


def _random(seed):
    gen = torch.Generator().manual_seed(seed)

    def random(*shape):
        return torch.randn(*shape, generator=gen)

    return random


def _miniature():
    # Smaller hidden width and channel counts; retain three GDP updates, two
    # key groups, and a complete nonlinear layer with output bias.
    rand = _random(1738)
    cfg = {
        "hidden_size": 16,
        "head_dim": 5,
        "rms_norm_eps": 1e-5,
        "layer_types": ["mlp"] * 5 + ["full_attention", "mlp", "linear_attention"],
        "n_input_layers": 8,
        "n_output_layers": 0,
        "n_recurrent_layers": 0,
        "linear_num_householder": 3,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 6,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 3,
        "model_type": "dory2",
        "hidden_act": "relu2",
        "loop_input_mixing": True,
    }
    weights = {
        "model.layers.5.mixer.o_proj.weight": rand(16, 30) / 6,
        "model.layers.6.norm.weight": rand(16),
        "model.layers.7.norm.weight": rand(16),
        "model.layers.7.mixer.conv1d.weight": rand(84, 1, 4) / 2,
        "model.layers.7.mixer.A_log": rand(4) / 4,
        "model.layers.7.mixer.dt_bias": rand(4) / 8,
    }
    for layer, tag, n, d in (
        (6, "up", 45, 16),
        (6, "down", 16, 45),
        (7, "q", 12, 16),
        (7, "k", 36, 16),
        (7, "v", 36, 16),
        (7, "a", 4, 16),
        (7, "b", 12, 16),
    ):
        prefix = f"model.layers.{layer}.mixer.{tag}_proj."
        weights[prefix + "weight"] = rand(n, d) / d**0.5
        if tag != "v":
            weights[prefix + "bias"] = rand(n) / 8
    return reference.Dory(cfg, weights)


@unittest.skipIf(torch is None, "requires torch")
class CausalCapture(unittest.TestCase):
    def test_reverse_queries_against_triangular_parallel_recurrence(self):
        rand = _random(1739)
        n, t, d, f = 4, 12, 7, 5
        q = rand(n, t, d).double()
        k = rand(n, t, 3, d).double()
        v = rand(n, t, 3, f).double()
        decay = -rand(n, t).abs().double() / 3
        beta = rand(n, t, 3).double().sigmoid()
        ends = torch.tensor([[0, 1], [3, 11], [1, 10], [8, 9]])
        full = reference.parallel(
            q[:, :, None],
            k[:, :, :, None],
            v[:, :, :, None],
            decay[..., None],
            beta[..., None],
        )
        expected = full[torch.arange(n)[:, None], ends, 0].flatten(1)
        args = (reference.unit(q), reference.unit(k), v, decay, beta, ends)
        dense, _ = cove._dense(*args)
        rev = cove._folded(*args)
        for result in (dense, rev):
            torch.testing.assert_close(result, expected, atol=1e-12, rtol=0)

    def test_full_mlp_and_all_gdp_channels(self):
        net = _miniature()
        rand = _random(1740)
        n, t = 3, 9
        x = rand(n, t, 16)
        pos = torch.tensor([[1, 3, 7], [1, 5, 8], [2, 4, 6]])
        heads = cove._head(net, x, pos)
        self.assertTrue(torch.equal(heads["h6"], net.layer(x, 6)))
        h = net.norm(net.layer(x, 6)) * net.w["model.layers.7.norm.weight"]
        prefix = "model.layers.7.mixer."

        def project(tag):
            return net.linear(prefix + tag + "_proj", h)

        packed = torch.cat([project(name) for name in "vkq"], -1)
        conv = F.conv1d(
            F.pad(packed.transpose(1, 2), (3, 0)),
            net.w[prefix + "conv1d.weight"],
            groups=84,
        )
        v, k, q = F.silu(conv.transpose(1, 2)).split((36, 36, 12), dim=-1)
        decay = -net.w[prefix + "A_log"].exp() * F.softplus(
            project("a") + net.w[prefix + "dt_bias"]
        )
        beta = project("b").sigmoid()
        full = reference.recurrent(
            q.double().reshape(n, t, 2, 6),
            k.double().reshape(n, t, 3, 2, 6),
            v.double().reshape(n, t, 3, 4, 3),
            decay.double(),
            beta.double().reshape(n, t, 3, 4),
        )
        expected = full[torch.arange(n)[:, None], pos[:, 1:], 0].flatten(1)
        torch.testing.assert_close(heads["read"], expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(heads["read"], heads["folded"], atol=1e-12, rtol=0)
        modified = x.clone()
        modified[torch.arange(t)[None] > pos[:, 2, None]] += 50
        second = cove._head(net, modified, pos)
        for key in ("read", "folded", "states"):
            self.assertTrue(torch.equal(heads[key], second[key]))

    def test_marker_only_before_group_expansion(self):
        net = _miniature()
        rand = _random(1741)
        n, t, d = 2, 8, 5
        q = rand(n, 6, t, d).double()
        k = rand(n, 2, t, d).double()
        v = rand(n, 2, t, d).double()
        h = rand(n, t, 16).double()
        marker = torch.tensor([1, 3])

        def full(values):
            out = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(3, 1),
                values.repeat_interleave(3, 1),
                is_causal=True,
            )
            return F.linear(
                out.transpose(1, 2).flatten(-2),
                net.w["model.layers.5.mixer.o_proj.weight"].double(),
            )

        causal = torch.ones(t, t, dtype=torch.bool).triu(1)
        scores = (q[:, :3] @ k[:, :1].transpose(-1, -2)) / d**0.5
        attention = scores.masked_fill(causal, -torch.inf).softmax(-1)
        selected = attention[torch.arange(n), :, :, marker].transpose(1, 2)
        scale = torch.tensor(0.375, dtype=torch.float64)
        dv = cove._write(net, h, selected, scale)
        for sign in (-1, 1):
            changed = v.clone()
            changed[torch.arange(n), 0, marker, :4] += sign * torch.tensor(
                [1.5, -1.5, 1.5, -1.5]
            )
            torch.testing.assert_close(
                full(changed) - full(v), sign * dv, atol=1e-12, rtol=0
            )
        self.assertFalse(dv[torch.arange(t)[None] < marker[:, None]].any())

    def test_train_only_scale_shapes_order_and_replay(self):
        net = _miniature()
        rand = _random(1742)
        n, t = 16, 10
        pos = torch.tensor([[1, 4, 8], [2, 5, 9]] * (n // 2))
        batch = torch.arange(n)[:, None].expand(-1, t)
        h5 = rand(n, t, 16)
        a = rand(n, t, 3).double().sigmoid()
        a[torch.arange(t)[None] < pos[:, 0, None]] = 0
        values = torch.full((n, t, 4), 2.0, dtype=torch.float64)
        values[n // 2 :] = -100
        values[torch.arange(t)[None] > pos[:, 2, None]] = 100

        def fake(net, ids, positions):
            i = ids[:, 0]
            return h5[i], a[i], values[i]

        log = io.StringIO()
        with (
            patch.multiple(cove, _N=n, _TRAIN=n // 2, _BATCH=4, _prefix=fake),
            contextlib.redirect_stdout(log),
        ):
            result = cove._collect(net, batch, pos)
        self.assertEqual(log.getvalue().count("completed batch"), 4)
        self.assertTrue(result["replay"].item())
        self.assertEqual(result["scale"].item(), 2)
        self.assertEqual(result["read"].shape, (n, 3, 6))
        self.assertEqual(result["text"].shape, (n, 4, 16))
        torch.testing.assert_close(result["folded"], result["read"], atol=1e-12, rtol=0)
        self.assertEqual(result["bodyTokens"].tolist(), [48, 48])
        for name in ("qChanges", "kChanges", "stateChanges"):
            self.assertEqual(result[name].shape, (2,))
            self.assertTrue((result[name] > 0).all())
        h6 = net.layer(h5, 6)
        for i, (m, b, _) in enumerate(pos.tolist()):
            expect = torch.stack(
                [
                    z
                    for matrix in (h5[i].double(), h6[i].double())
                    for z in (matrix[m + 1 : b + 1].mean(0), matrix[b])
                ]
            )
            torch.testing.assert_close(result["text"][i], expect)
        for col, sign in enumerate((-1, 0, 1)):
            delta = cove._write(net, h5, a, result["scale"])
            expected = cove._head(net, h5 + sign * delta, pos)["read"]
            torch.testing.assert_close(
                result["read"][:, col], expected, atol=1e-6, rtol=1e-6
            )

    def test_token_spans(self):
        class FakeTokenizer:
            def encode(self, text, *, add_special_tokens):
                if add_special_tokens:
                    raise AssertionError("Unexpected extra token")
                return SimpleNamespace(ids=[ord(c) for c in text])

        rows = [[str(i), "qq", "xyz"] for i in range(192)]
        batch, pos, lengths = cove.segments(FakeTokenizer(), rows)
        self.assertEqual(batch[0, :7].tolist(), [1, *map(ord, "0qqxyz")])
        self.assertEqual(pos[0].tolist(), [1, 3, 6])
        self.assertEqual(pos[-1].tolist(), [3, 5, 8])
        self.assertTrue(torch.equal(lengths, pos[:, 2] + 1))
        for invalid in (
            rows[:-1],
            [["x", "q"], *rows[1:]],
            [["x", "", "z"], *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                cove.segments(FakeTokenizer(), invalid)
