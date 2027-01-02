"""Continuous trust, cached projections, and rollback on synthetic CPU blocks."""

import unittest

import numpy as np
from rtm_repair_memodaypolyhistory_qwen import probability, read
from rtm_repair_memodayreflect_linear import predict
from test_repair_memodayconfidencepair import torch, toy_block

if torch is not None:
    from rtm_repair_memodaypolyhistory_layer import Reader


class PolyHistory(unittest.TestCase):
    def test_probability_from_unsmoothed_counts(self):
        # Average the two Laplace-smoothed positive fractions independently.
        recent = np.arange(32) % 9
        for n in (8, 13, 4097):
            older = (n - 8) * np.arange(32) // 31
            sums = np.stack((2 * (older + recent) - n, 2 * recent - 8))
            expected = ((older + 1) / (n - 6) + (recent + 1) / 10) / 2
            p = probability(sums, n)
            self.assertEqual(p.dtype, np.float32)
            np.testing.assert_allclose(p, expected, rtol=0, atol=4e-8)
            np.testing.assert_allclose(probability(-sums, n), 1 - p, rtol=0, atol=6e-8)

    def test_saved(self):
        self.assertTrue(read(9429)["reproduced"])


@unittest.skipUnless(torch is not None, "Requires torch")
class PolyHistoryReader(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9426)
            self.blocks = [toy_block(g, functional=g) for g in (False, True)]
            reports = torch.randn(64, 4, 7)
        edges = torch.tensor([[0, 2], [2, 1], [1, 3], [3, 0]])
        self.index = edges.repeat(64, 1, 1)
        self.index[1::2] = edges.flip((0, 1))
        self.x = reports[torch.arange(64)[:, None], self.index.permute(2, 0, 1)]
        self.heads = {}
        rng = np.random.default_rng(9427)
        for key in ("inside", "avgX", "avgZ"):
            for part in ("loc", "sd", "w", "bias"):
                a = rng.normal(size=(2,) if part == "bias" else (2, 7))
                self.heads[f"{key}_{part}"] = abs(a) + 0.5 if part == "sd" else a

    def reference(self, block, gemma, p):
        x = self.x.flatten(1, 2).repeat(1, 2, 1)
        w = p.repeat_interleave(16)[:, None]

        def blend(pair):
            return w * pair[0] + (1 - w) * pair[1]

        norm = (
            block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
        )
        post = block.post_feedforward_layernorm if gemma else torch.nn.Identity()
        mlp = block.mlp
        gate = blend(mlp.act_fn(mlp.gate_proj(norm(x))))
        up = blend(mlp.up_proj(norm(x)))
        inside = blend(x) + post(mlp.down_proj(gate * up))
        z = blend(block(x))
        return inside, inside, blend(x), z, z, block(x.mean(0))

    def test_full_states_and_language_scores(self):
        p = torch.linspace(0, 1, 32)
        keys = ("inside", "inside", "avgX", "avgZ", "inside", "inside")
        with torch.inference_mode():
            for gemma, block in enumerate(self.blocks):
                r = Reader(block, {"x": self.x}, self.heads, self.index, gemma)
                for arm, target in enumerate(self.reference(block, gemma, p)):
                    with self.subTest(gemma=gemma, arm=arm):
                        cache = r.prepare(arm)
                        self.assertEqual(len(cache), (0, 2, 0, 1, 1, 1)[arm])
                        for item in cache:
                            self.assertEqual(item.shape, (256, 7))
                            self.assertEqual(
                                item.untyped_storage().nbytes(), 256 * 7 * 4
                            )
                        state, score = r.read(arm, cache, p)
                        self.assertTrue(state.is_contiguous())
                        torch.testing.assert_close(state, target, atol=1e-5, rtol=0)
                        rows = target.view(128, 4, 7).numpy()
                        want = predict(rows, self.heads, keys[arm]).reshape(32, 16)
                        self.assertEqual(score.dtype, torch.float32)
                        np.testing.assert_allclose(
                            score.numpy(), want, atol=1e-5, rtol=0
                        )

    def test_edit_and_rollback_do_not_alias_cache_or_previous_outputs(self):
        p = torch.linspace(0, 1, 32)
        edited = p.clone()
        edited[17] = 0.125
        with torch.inference_mode():
            for gemma, block in enumerate(self.blocks):
                r = Reader(block, {"x": self.x}, self.heads, self.index, gemma)
                for arm in range(6):
                    with self.subTest(gemma=gemma, arm=arm):
                        cache = r.prepare(arm)
                        state, score = r.read(arm, cache, p)
                        changed, new = r.read(arm, cache, edited)
                        rows = (changed != state).view(32, -1).any(1)
                        expected = (torch.arange(32) == 17) & (arm != 5)
                        self.assertTrue(torch.equal(rows, expected))
                        self.assertTrue(torch.equal((new != score).any(1), expected))
                        changed.fill_(float("nan"))
                        new.fill_(float("nan"))
                        restored, again = r.read(arm, cache, p)
                        self.assertTrue(torch.equal(restored, state))
                        self.assertTrue(torch.equal(again, score))
