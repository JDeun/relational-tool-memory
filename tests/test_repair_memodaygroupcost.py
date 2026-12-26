"""Synthetic full-state routing checks and published group-cost diagnostics."""

import unittest

import numpy as np

try:
    import torch
    from rtm_repair_memodaygroupcost_layer import RoutedReader
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def toy_block():
    nn = torch.nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(7, 11, bias=False)
            self.up_proj = nn.Linear(7, 11, bias=False)
            self.down_proj = nn.Linear(11, 7, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    block = nn.Module()
    block.mlp = MLP()
    block.post_attention_layernorm = nn.RMSNorm(7)
    block.pre_feedforward_layernorm = nn.LayerNorm(7)
    block.post_feedforward_layernorm = nn.RMSNorm(7)
    return block


@unittest.skipIf(torch is None, "Requires torch")
class SyntheticReader(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            self.block = toy_block()
            reports = torch.randn(64, 4, 7)
            self.signs = 2 * torch.randint(0, 2, (3, 32), dtype=torch.int8) - 1
        rng = np.random.default_rng(43)
        self.heads = {}
        for name in ("shared", "direct", "post"):
            for suffix in ("loc", "sd", "w", "bias"):
                a = rng.standard_normal((2,) if suffix == "bias" else (2, 7))
                self.heads[name + "_" + suffix] = abs(a) + 0.5 if suffix == "sd" else a
        edges = torch.tensor([[0, 2], [3, 1], [1, 0], [2, 3]])
        self.index = edges.repeat(64, 1, 1)
        self.index[1::2] = edges.flip((0, 1))
        self.x = reports[torch.arange(64)[:, None], self.index.permute(2, 0, 1)]

    def reference(self, gemma, sign):
        # Evaluate all 512 requested rows directly, without packing endpoints.
        norm, post = self.block.post_attention_layernorm, torch.nn.Identity()
        if gemma:
            norm, post = (
                self.block.pre_feedforward_layernorm,
                self.block.post_feedforward_layernorm,
            )
        mean = self.x.mean(0)
        positive = sign.reshape(2, 16).repeat_interleave(4, dim=1) > 0
        x = torch.where(positive[..., None, None], *self.x)
        mlp = self.block.mlp
        gate = mlp.act_fn(mlp.gate_proj(norm(mean)))
        h = x + post(mlp.down_proj(gate * mlp.up_proj(norm(x))))
        off = (mean + post(mlp(norm(mean)))).expand_as(x)
        z = x + post(mlp(norm(x)))
        lang = torch.arange(64) % 2
        paths = (
            (h, "shared"),
            (off, "shared"),
            (x, "direct"),
            (z, "post"),
            (z, "shared"),
        )
        for state, head in paths:
            loc, sd, w, b = (
                torch.from_numpy(self.heads[head + "_" + k])[lang, None]
                for k in ("loc", "sd", "w", "bias")
            )
            score = (((state - loc) / sd) * w).sum(-1) + b
            yield state, score.float(), score > 0

    def test_full_states_scores_and_decisions_for_both_blocks(self):
        original = {k: v.clone() for k, v in self.block.state_dict().items()}
        with torch.no_grad():
            for gemma in (False, True):
                reader = RoutedReader(self.block, self.x, self.heads, gemma, self.index)
                for i, sign in enumerate(self.signs):
                    for arm, expected in enumerate(self.reference(gemma, sign)):
                        with self.subTest(gemma=gemma, sign=i, arm=arm):
                            state, score, pred = reader(arm, sign)
                            self.assertEqual(state.shape, (2, 64, 4, 7))
                            self.assertEqual(score.shape, (2, 64, 4))
                            self.assertEqual(state.dtype, torch.float32)
                            self.assertEqual(score.dtype, torch.float32)
                            self.assertEqual(pred.dtype, torch.bool)
                            self.assertTrue(
                                torch.allclose(state, expected[0], atol=1e-5)
                            )
                            self.assertTrue(
                                torch.allclose(score, expected[1], atol=1e-5)
                            )
                            self.assertTrue(torch.equal(pred, expected[2]))
        for key, value in self.block.state_dict().items():
            self.assertTrue(torch.equal(value, original[key]))

    def test_post_and_hz_share_inputs_but_recompute_unique_rows_each_time(self):
        reader = RoutedReader(self.block, self.x, self.heads, False, self.index)
        rows = []

        def count(module, args):
            rows.append(args[0].numel() // args[0].shape[-1])

        with self.block.mlp.register_forward_pre_hook(count), torch.no_grad():
            reader(2, self.signs[0])
            self.assertEqual(rows, [])
            for sign in self.signs:
                z, post, _ = reader(3, sign)
                state, hz, _ = reader(4, sign)
                self.assertTrue(torch.equal(state, z))
                self.assertFalse(torch.equal(post, hz))
        self.assertEqual(rows, [256] * 6)

    def test_inconsistent_report_identity_and_invalid_routing_rejected(self):
        bad = self.x.clone()
        bad[1, -1, -1, 0] += 1
        with self.assertRaises(ValueError):
            RoutedReader(self.block, bad, self.heads, True, self.index)
        index = self.index.clone()
        index[0, 0, 0] = 1
        with self.assertRaises(ValueError):
            RoutedReader(self.block, self.x, self.heads, False, index)
        reader = RoutedReader(self.block, self.x, self.heads, False, self.index)
        sign = self.signs[0]
        for arm, value in ((0, sign[:-1]), (2, sign.float()), (5, sign)):
            with self.assertRaises(ValueError):
                reader(arm, value)


class PublishedGroupCost(unittest.TestCase):
    def test_stability_and_reproduction(self):
        import rtm_repair_memodaygroupcost_qwen as m

        for stage, key in ((9350, "stable"), (9351, "reproduced")):
            flags = np.asarray(m.read(stage)[key])
            self.assertGreater(flags.size, 0)
            self.assertEqual(flags.dtype, np.bool_)
            self.assertTrue(flags.all())
