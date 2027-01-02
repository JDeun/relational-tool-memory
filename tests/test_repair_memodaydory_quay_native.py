"""Independent causal and algebraic checks with random CPU tensors only."""

import unittest
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_quay_capture as capture
    import rtm_repair_memodaydory_quay_native as native
    from torch.nn import functional as F


def _random(seed):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    return rand


def bundle(n=224, width=24, active=9, channels=16, tokens=13):
    """Random panel inputs for downstream off-grid tests, no checkpoint."""
    if tokens < 12:
        raise ValueError("Need enough room for marker, instruction and tail")
    rand = _random(492500)
    i = torch.arange(n)
    marker = 1 + i % 3
    stop = marker + 2 + (i // 3) % 3
    end = tokens - 1 - i % 2
    pos = torch.stack([marker, stop, end], 1)
    axis = torch.arange(tokens)
    logits = (
        rand(n, 3, tokens, tokens).tril().masked_fill(axis[:, None] < axis, -torch.inf)
    )
    weight = logits.softmax(-1).gather(
        -1, pos[:, None, None, :2].expand(n, 3, tokens, 2)
    )
    root = width**0.5
    arrays = {
        "positions": pos,
        "lengths": end + 1,
        "generalIdentity": torch.ones(8, dtype=torch.bool),
        "base5": rand(n, tokens, width).float(),
        "base6": rand(n, tokens, width).float(),
        "weights": weight.transpose(1, 2),
        "basis5": rand(width, 12) / root,
        "basis6": rand(width, active) / root,
        "eps": torch.tensor(1e-5, dtype=torch.float64),
        "scale": torch.tensor(0.7, dtype=torch.float64),
        "up6": rand(active, width) / root,
        "bias6": rand(active) / 3,
        "select": torch.arange(active),
        "proj7": rand(3 * channels, width) / root,
        "bias7": rand(3 * channels) / 3,
        "taps": rand(3 * channels, 4) / 2,
    }
    return {name: t.numpy() for name, t in arrays.items()}


def _toy_net():
    # Keep the checked residual and head dimensions. Two KV groups suffice
    # to expose accidental writes to heads outside the first group.
    cfg = {
        "rms_norm_eps": 1e-5,
        "head_dim": 128,
        "num_attention_heads": 6,
        "num_key_value_heads": 2,
        "linear_num_householder": 3,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 32,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 3,
    }
    rand = _random(192001)
    h = 3072
    weights = {}
    for layer in range(5, 8):
        prefix = f"model.layers.{layer}."
        weights[prefix + "norm.weight"] = rand(h)

    for layer, tag, rows, cols in (
        (5, "q", 768, h),
        (5, "k", 256, h),
        (5, "v", 256, h),
        (5, "o", h, 768),
        (6, "up", 8, h),
        (6, "down", h, 8),
        (7, "v", 288, h),
        (7, "k", 192, h),
        (7, "q", 64, h),
    ):
        name = f"model.layers.{layer}.mixer.{tag}_proj."
        weights[name + "weight"] = rand(rows, cols) / cols**0.5
        if tag != "k":
            weights[name + "bias"] = rand(rows) / 7
    weights["model.layers.7.mixer.conv1d.weight"] = rand(544, 1, 4)

    def norm(x):
        return x / (x.square().mean(-1, keepdim=True) + cfg["rms_norm_eps"]).sqrt()

    return SimpleNamespace(c=cfg, w=weights, norm=norm)


@unittest.skipIf(torch is None, "requires torch")
class QuayNative(unittest.TestCase):
    def test_dynamic_projection_and_gradient(self):
        a = native.panel(bundle(7), start=1, size=6)
        i = torch.tensor([5, 0, 3, 3])
        rand = _random(21999)
        shift = rand(4, 4).requires_grad_()
        for late in (False, True):
            direct = native.compressed(a, i, shift, late)
            dense = native.explicit(a, i, shift, late)[:3]
            for x, y in zip(direct, dense, strict=True):
                torch.testing.assert_close(x, y, atol=1e-11, rtol=1e-11)
            # The same weighted functional probes all three differentiable outputs.
            weights = [rand(*v.shape) for v in direct]

            def gradient(results, weights=weights):
                loss = sum((x * y).sum() for x, y in zip(results, weights, strict=True))
                return torch.autograd.grad(loss, shift)[0]

            left, right = gradient(direct), gradient(dense)
            self.assertTrue(left.isfinite().all())
            self.assertGreater(float(left.abs().max()), 1e-6)
            torch.testing.assert_close(left, right, atol=1e-10, rtol=1e-10)

    def test_causality_and_mask(self):
        data = bundle(6)
        a = native.panel(data, size=6)
        i = torch.arange(6)
        shift = _random(391)(6, 4)
        mask = native.body(a["pos"], a["x"].shape[1])
        zeros = torch.zeros_like(shift)
        plain = native.explicit(a, i, zeros, False)
        for result, base in zip(
            plain, (a["base"], a["channels"], a["att"], a["x"], a["y"]), strict=True
        ):
            self.assertTrue(torch.equal(result, base))
        for late in (False, True):
            out = native.explicit(a, i, shift, late)
            _, channels, att, x, y = out
            before = torch.arange(mask.shape[1]) < a["pos"][:, int(late), None]
            for actual, original in (
                (x, a["x"]),
                (y, a["y"]),
                (channels, a["channels"]),
            ):
                self.assertTrue(torch.equal(actual[before], original[before]))
                self.assertTrue((actual[mask] != original[mask]).any())
            self.assertFalse(att[~mask].any())
            torch.testing.assert_close(att.sum(-1), torch.ones_like(att[:, 0]))
            self.assertEqual(
                int(((x != a["x"]).any(-1) & mask).sum()),
                len(i) if late else int(mask.sum()),
            )
        # Corrupt padding only. Final query, body attention and summary
        # must be unchanged, even after convolution.
        pad = torch.arange(mask.shape[1]) > a["pos"][:, 2, None]
        self.assertTrue(pad.any())
        for name in ("base5", "base6"):
            data[name][pad.numpy()] = 1e5
        b = native.panel(data, size=6)
        for j in (0, 2):
            self.assertTrue(
                torch.equal(
                    native.compressed(a, i, shift, False)[j],
                    native.compressed(b, i, shift, False)[j],
                )
            )

    def test_projection_against_full_sdpa_and_grouped_convolution(self):
        net = _toy_net()
        rand = _random(1792)
        hidden = rand(2, 10, 3072)
        slots = torch.tensor([[1, 4, 9], [2, 5, 9]])
        rows = torch.arange(len(slots))
        selected = torch.tensor([5, 0, 2, 3])
        shifts = rand(2, 4)
        weights, values = capture.route(net, hidden, slots)
        shared = capture.fixed(net, selected)

        def linear(x, layer, tag):
            name = f"model.layers.{layer}.mixer.{tag}_proj."
            return F.linear(x, net.w[name + "weight"], net.w.get(name + "bias"))

        def norm(x, layer):
            return net.norm(x) * net.w[f"model.layers.{layer}.norm.weight"]

        u = norm(hidden, 5)
        q, k, v = [
            linear(u, 5, t).reshape(2, 10, -1, 128).transpose(1, 2) for t in "qkv"
        ]
        torch.testing.assert_close(values, v[:, 0, :, :4])

        def sdpa(value):
            heads = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(3, 1),
                value.repeat_interleave(3, 1),
                is_causal=True,
            )
            return hidden + linear(heads.transpose(1, 2).flatten(2), 5, "o")

        x = sdpa(v)
        activation = linear(norm(x, 6), 6, "up").relu().square()
        y = x + linear(activation, 6, "down")
        shared.update(
            {
                "base5": x,
                "base6": y,
                "weights": weights,
                "positions": slots,
                "scale": values.square().mean().sqrt(),
            }
        )
        a = native.panel({k: t.numpy() for k, t in shared.items()}, size=2)
        for late in (False, True):
            # Reference modifies V before expansion and recomputes all heads,
            # including the untouched second group and the full O projection.
            value = v.clone()
            value[rows, 0, slots[:, int(late)], :4] += shifts
            full = sdpa(value)
            actual = native.explicit(a, rows, shifts, late)
            torch.testing.assert_close(actual[3], full, atol=1e-11, rtol=1e-11)
            # Only the selected MLP neurons react to the intervention.
            updated = activation.clone()
            updated[..., selected] = (
                linear(norm(full, 6), 6, "up").relu().square()[..., selected]
            )
            next_hidden = full + linear(updated, 6, "down")
            torch.testing.assert_close(actual[4], next_hidden, atol=1e-11, rtol=1e-11)
            z = norm(next_hidden, 7)
            packed = torch.cat([linear(z, 7, t) for t in "vkq"], dim=-1)
            kernel = net.w["model.layers.7.mixer.conv1d.weight"]
            conv = F.conv1d(F.pad(packed.transpose(1, 2), (3, 0)), kernel, groups=544)
            all_v, all_k, all_q = F.silu(conv.transpose(1, 2)).split(
                (288, 192, 64), dim=-1
            )
            channels = torch.cat(
                [all_q[..., :16], all_k[..., 128:144], all_v[..., 192:208]], -1
            )
            torch.testing.assert_close(actual[1], channels, atol=1e-11, rtol=1e-11)

    def test_segments_and_positions(self):
        class ToyTokenizer:
            def encode(self, text, *, add_special_tokens):
                if add_special_tokens:
                    raise AssertionError("unexpected extra tokens")
                return SimpleNamespace(ids=list(map(ord, text)))

        rows = [[str(i), "xy", "abcd"] for i in range(224)]
        ids, pos, lengths = capture.segments(ToyTokenizer(), rows)
        self.assertEqual(pos[0].tolist(), [1, 3, 7])
        self.assertEqual(pos[-1].tolist(), [3, 5, 9])
        self.assertEqual(lengths[0].item(), 8)
        self.assertEqual(ids[0, :8].tolist(), [1, *map(ord, "0xyabcd")])
        for bad in (rows[1], ["X", "x", "abcd"], ["X", "xy", "abc"]):
            with self.assertRaises(ValueError):
                capture.segments(ToyTokenizer(), [bad, *rows[1:]])
        for invalid in ([0, 3, 7], [1, 1, 7], [1, 3, 3], [1, 3, 13]):
            data = bundle(1)
            data["positions"][0] = invalid
            with self.assertRaises(ValueError):
                native.panel(data, size=1)
