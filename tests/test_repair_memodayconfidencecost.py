"""Compare packed confidence routes against expanded synthetic FP32 blocks."""

import unittest

import numpy as np
from rtm_repair_memodayreflect_linear import predict
from test_repair_memodayconfidencepair import torch, toy_block

if torch is not None:
    from rtm_repair_memodayconfidencecost_layer import ARMS, IDS, prepare


@unittest.skipIf(torch is None, "Requires torch")
class ConfidenceCost(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            self.blocks = [toy_block(g, functional=g) for g in (False, True)]
            reports = torch.randn(64, 4, 7)
            self.signs = 2 * torch.randint(2, (3, 32), dtype=torch.int8) - 1
        edges = torch.tensor([[0, 2], [3, 1], [1, 0], [2, 3]])
        self.index = edges.repeat(64, 1, 1)
        self.index[1::2] = edges.flip((0, 1))
        self.x = reports[torch.arange(64)[:, None], self.index.permute(2, 0, 1)]
        self.levels = [torch.full((32,), k, dtype=torch.int8) for k in (4, 8)]
        self.levels.append(4 + torch.arange(32, dtype=torch.int8) % 5)
        self.heads = {}
        rng = np.random.default_rng(43)
        for key in ("direct", "post", "shared", "concat", "postConcat"):
            width = 14 if key.lower().endswith("concat") else 7
            for part in ("loc", "sd", "w", "bias"):
                a = rng.standard_normal((2,) if part == "bias" else (2, width))
                self.heads[key + "_" + part] = abs(a) + 0.5 if part == "sd" else a

    def reference(self, block, gemma, sign, level):
        # Expand both institutions and both endpoints before applying the MLP.
        x = self.x.flatten(1, 2).repeat(1, 2, 1)
        z = block(x)
        positive = sign.repeat_interleave(16)[:, None] > 0
        c = level.repeat_interleave(16)[:, None].float() / 8

        def select(pair):
            return torch.where(positive, pair[0], pair[1])

        def blend(pair):
            return c * select(pair) + (1 - c) * select(pair.flip(0))

        def joined(pair):
            return torch.cat([select(pair), pair.mean(0)], -1)

        norm = (
            block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
        )
        post = block.post_feedforward_layernorm if gemma else torch.nn.Identity()
        mlp = block.mlp
        gate = mlp.act_fn(mlp.gate_proj(norm(x)))
        up = mlp.up_proj(norm(x))
        product = blend(x) + post(mlp.down_proj(blend(gate) * blend(up)))
        mean = blend(x) + post(mlp.down_proj(blend(gate * up)))
        for state, key in (
            (product, "shared"),
            (select(x), "direct"),
            (select(z), "post"),
            (select(z), "shared"),
            (blend(x), "direct"),
            (blend(z), "post"),
            (blend(z), "shared"),
            (mean, "shared"),
            (joined(x), "concat"),
            (joined(z), "postConcat"),
            (product, "shared"),
        ):
            features = state.reshape(128, 4, -1).numpy()
            yield predict(features, self.heads, key).reshape(2, 16, 16)

    def test_all_scores(self):
        self.assertEqual(IDS, (0, 3, 4, 5, 6, 7, 8, 9, 12, 13, 0))
        self.assertEqual(len(ARMS), len(IDS))
        with torch.inference_mode():
            for gemma, block in enumerate(self.blocks):
                raw = {"x": self.x.numpy()}
                run = prepare(block, raw, self.heads, self.index.numpy(), gemma)
                for sign in self.signs:
                    for level in self.levels:
                        ref = self.reference(block, gemma, sign, level)
                        for arm, expected in enumerate(ref):
                            with self.subTest(gemma=gemma, arm=ARMS[arm]):
                                score = run(arm, sign, level)
                                self.assertEqual(score.shape, (2, 16, 16))
                                self.assertEqual(score.dtype, torch.float32)
                                np.testing.assert_allclose(
                                    score.numpy(), expected, atol=1e-5, rtol=0
                                )

    def test_sparse_recomputes_only_uncertain_pairs_after_base(self):
        rows = []

        def count(module, args):
            rows.append(args[0].shape[0])

        with torch.inference_mode():
            for gemma, block in enumerate(self.blocks):
                run = prepare(block, self.x, self.heads, self.index, gemma)
                with block.mlp.down_proj.register_forward_pre_hook(count):
                    for level in self.levels:
                        rows.clear()
                        run(ARMS.index("sparse"), self.signs[0], level)
                        extra = 16 * int((level < 8).sum())
                        self.assertEqual(rows, [256, extra] if extra else [256])
