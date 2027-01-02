"""Synthetic CPU checks of causal prefix sharing with separate writable endpoints."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    import rtm_repair_memodaydory_pair as pair
    from rtm_repair_memodaydory_compact import Compact
    from rtm_repair_memodaydory_model import Dory
    from rtm_repair_memodaydory_read import run


def toy(dtype):
    """Small random weights covering all three mixers in each block."""
    rng = torch.Generator(device="cpu").manual_seed(5823)

    def rand(*size):
        return 0.15 * torch.randn(*size, dtype=dtype, generator=rng, device="cpu")

    cfg = {
        "model_type": "dory2",
        "hidden_size": 8,
        "hidden_act": "relu2",
        "intermediate_size": 13,
        "n_input_layers": 3,
        "n_recurrent_layers": 3,
        "n_output_layers": 3,
        "layer_types": ["linear_attention", "full_attention", "mlp"] * 3,
        "loop_conditioning_max_loops": 4,
        "loop_conditioning_hidden_size": 6,
        "loop_adapter_rank": 3,
        "loop_input_mixing": True,
        "rms_norm_eps": 1e-5,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 2,
        "linear_num_householder": 3,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 3,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 2,
        "linear_conv_kernel_dim": 4,
    }
    w = {
        "model.embed_tokens.weight": rand(32, 8),
        "lm_head.weight": rand(32, 8),
        "model.norm_f.weight": 1 + rand(8),
        "model.loop_seam.entry_norm.weight": 1 + rand(8),
        "model.state_update.base_alpha_raw": rand(8),
    }

    def linear(path, out, width, bias=False):
        w[path + ".weight"] = rand(out, width)
        if bias:
            w[path + ".bias"] = rand(out)

    linear("model.loop_conditioner.mlp.0", 6, 12, True)
    linear("model.loop_conditioner.mlp.2", 6, 6, True)
    linear("model.state_update.proj", 8, 8, True)
    for tag in ("entry_gamma", "entry_beta", "input_mix", "exit_gate"):
        linear("model.loop_seam." + tag, 8, 6, True)
    for i, kind in enumerate(cfg["layer_types"]):
        path = f"model.layers.{i}."
        w[path + "norm.weight"] = 1 + rand(8)
        if i >= 3:
            cond = path + "loop_conditioning."
            for tag in ("gamma_head", "beta_head", "gate_head"):
                linear(cond + tag, 8, 6, True)
            linear(cond + "adapter_gate", 3, 6, True)
            linear(cond + "down_proj", 3, 8)
            linear(cond + "up_proj", 8, 3)
        mixer = path + "mixer."
        if kind == "mlp":
            linear(mixer + "up_proj", 13, 8)
            linear(mixer + "down_proj", 8, 13)
        elif kind == "full_attention":
            for tag, size in zip("qkvo", (8, 4, 4, 8), strict=True):
                linear(mixer + tag + "_proj", size, 8)
        else:
            for tag, size in zip("vkqabz", (24, 18, 6, 4, 12, 8), strict=True):
                linear(mixer + tag + "_proj", size, 8)
            linear(mixer + "out_proj", 8, 8)
            w[mixer + "conv1d.weight"] = rand(48, 1, 4)
            w[mixer + "A_log"] = rand(4)
            w[mixer + "dt_bias"] = rand(4)
            w[mixer + "norm.weight"] = 1 + rand(8)
    params = {
        "base": None,
        "directX": (rand(17, 1),),
        "directZ": (rand(17, 1),),
        "rtm": (rand(17, 4), rand(4, 8)),
    }
    return cfg, w, params


@unittest.skipIf(torch is None, "requires torch")
class CompactPairs(unittest.TestCase):
    def setUp(self):
        # The second pair is identical. The last pair shares its prefix with
        # another pair and one of its sequences is a prefix of the other.
        rows = (
            [1, 2, 3, 4, 5, 6, 7],
            [1, 2, 3, 4, 9, 6, 7],
            [1, 8, 9, 2, 4, 5],
            [1, 8, 9, 2, 4, 5],
            [1, 4, 7, 8, 9, 4, 2, 3],
            [1, 4, 7, 5, 9, 4, 2, 3],
            [1, 2, 3, 4, 5, 6, 7, 8],
            [1, 2, 3, 4, 5, 6, 7, 8, 9],
        )
        self.tok = torch.tensor([r + [0] * (11 - len(r)) for r in rows])
        self.marks = torch.tensor(
            [[len(r) - 1, 1 + i % 2, 2 - i % 2] for i, r in enumerate(rows)]
        )
        self.pos = core.positions(self.marks)
        self.cfg, self.w, self.params = toy(torch.float64)
        self.full = Dory(self.cfg, self.w)
        self.net = Compact(self.cfg, self.w)
        self.enterContext(patch.object(core, "YN", (4, 15)))

    def test_projection_layout(self):
        net = self.net
        short = net.prepare(self.tok, self.marks)
        self.assertEqual(short.shape, (8, 9))
        self.assertEqual(net.prefix.tolist(), [4, 5, 3, 7])
        valid = torch.arange(9) <= self.marks[:, :1]
        self.assertEqual(net.n_unique, int(valid.sum()) - 19)
        selected = short.flatten()[net.gather]
        torch.testing.assert_close(selected[net.expand[valid]], short[valid])
        self.assertTrue((net.expand[~valid] == net.n_unique).all())
        endpoints = net.expand[self.pos[:2]]
        self.assertEqual(endpoints.unique().numel(), len(short))
        self.assertTrue((torch.bincount(net.expand[valid])[endpoints] == 1).all())
        for i in range(0, len(short), 2):
            ids = set(net.expand[i : i + 2][valid[i : i + 2]].tolist())
            others = set(net.expand[:i][valid[:i]].tolist())
            self.assertTrue(ids.isdisjoint(others))

    def test_every_valid_position(self):
        for dtype, tol in ((torch.float64, 1e-10), (torch.float32, 3e-5)):
            cfg, weights, _ = toy(dtype)
            full, compact = Dory(cfg, weights), Compact(cfg, weights)
            dense = full.encode(self.tok)
            for loops in (1, 2):
                with self.subTest(dtype=dtype, loops=loops):
                    trimmed = compact.prepare(self.tok, self.marks)
                    x = compact.encode(trimmed)
                    valid = torch.arange(trimmed.size(1)) <= self.marks[:, :1]
                    # Force different writes on rows with identical token IDs.
                    changes = torch.eye(len(trimmed), dtype=dtype) * 0.02
                    edited = core.shifted(x, self.pos, changes)
                    reference = core.shifted(dense, self.pos, changes)
                    result = compact.finish(x, loops, state=edited)
                    expected = full.finish(dense, loops, state=reference)
                    for actual, baseline in ((x, dense), (result, expected)):
                        torch.testing.assert_close(
                            actual[valid],
                            baseline[:, : valid.size(1)][valid],
                            rtol=tol,
                            atol=tol,
                        )
                    self.assertFalse(torch.equal(result[2, 5], result[3, 5]))

    def test_every_arm(self):
        for arm, name in zip(pair.ARMS, pair.SOURCE, strict=True):
            with self.subTest(arm=arm):
                w = self.params[name]
                expected = pair.apply(self.full, self.tok, self.marks, arm, w)
                trimmed = self.net.prepare(self.tok, self.marks)
                actual = pair.apply(self.net, trimmed, self.marks, arm, w)
                torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)

    def test_two_loop_enhancement(self):
        # pair.apply fixes depth to one. Also test the same feature changes
        # through two recurrent passes, including the second entry seam.
        def scores(net, ids):
            x = net.encode(ids)
            f = pair.enhance(core.features(x, self.pos))
            z = net.finish(x, 2)
            g = pair.enhance(core.features(z, self.pos))
            base = core.margin(net, z, self.pos)
            if net is self.net:
                ids = net.prepare(self.tok, self.marks)
            x = net.encode(ids)
            delta = core.writer(x, self.pos, f, self.params["rtm"])
            edited = net.finish(x, 2, core.shifted(x, self.pos, delta))
            return torch.stack(
                (
                    base + (f @ self.params["directX"][0]).squeeze(-1),
                    base + (g @ self.params["directZ"][0]).squeeze(-1),
                    core.margin(net, edited, self.pos),
                )
            )

        expected = scores(self.full, self.tok)
        actual = scores(self.net, self.net.prepare(self.tok, self.marks))
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)

    def test_loop_controls_and_zero(self):
        for loops in (1, 2):
            base = run(self.full, self.tok, self.marks, loops, "base", None)
            for arm in (*pair.ARMS[:4], "post", "zero", "noRelation"):
                with self.subTest(arm=arm, loops=loops):
                    w = self.params.get(arm, self.params["rtm"])
                    expected = run(self.full, self.tok, self.marks, loops, arm, w)
                    trimmed = self.net.prepare(self.tok, self.marks)
                    actual = run(self.net, trimmed, self.marks, loops, arm, w)
                    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
                    if arm == "zero":
                        torch.testing.assert_close(actual, base, atol=1e-10, rtol=1e-10)

    def test_local_edit_and_reversal(self):
        def score():
            args = self.marks, "strongRTM", self.params["rtm"]
            expected = pair.apply(self.full, self.tok, *args)
            short = self.net.prepare(self.tok, self.marks)
            actual = pair.apply(self.net, short, *args)
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
            return actual

        first = score()
        self.tok[0, 1] = 20
        updated = score()
        self.assertFalse(torch.equal(updated[:2], first[:2]))
        torch.testing.assert_close(updated[2:], first[2:], atol=1e-10, rtol=1e-10)
        self.tok[0, 1] = 2
        torch.testing.assert_close(score(), first, atol=0, rtol=0)

    def test_invalidated_prefix_is_rejected(self):
        def corrupt(state):
            changed = state.clone()
            changed[1, 1, 0] += 1
            return changed

        for late in (False, True):
            x = self.net.encode(self.net.prepare(self.tok, self.marks))
            with self.assertRaises(ValueError):
                if late:
                    self.net.finish(x, 2, after=corrupt)
                else:
                    self.net.finish(x, 2, state=corrupt(x))
            with self.assertRaises(ValueError):
                self.net.finish(x, 2)

    def test_single_use_and_modified_inputs(self):
        ids = self.net.prepare(self.tok, self.marks)
        ids[1, 0] += 1
        with self.assertRaises(ValueError):
            self.net.encode(ids)
        loc = self.marks.clone()
        x = self.net.encode(self.net.prepare(self.tok, loc))
        loc[2, 1] = 0
        with self.assertRaises(ValueError):
            self.net.finish(x, 1)
        x = self.net.encode(self.net.prepare(self.tok, self.marks))
        self.net.finish(x, 1)
        with self.assertRaises(ValueError):
            self.net.finish(x, 1)
