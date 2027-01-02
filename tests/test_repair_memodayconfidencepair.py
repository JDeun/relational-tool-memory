"""Confidence-dependent gate products in complete synthetic feed-forward blocks."""

import unittest

import numpy as np

try:
    import torch
    from rtm_repair_memodayconfidencepair_layer import intervene, mix
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def toy_block(gemma, functional):
    nn = torch.nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(7, 11, bias=False)
            self.up_proj = nn.Linear(7, 11, bias=False)
            self.down_proj = nn.Linear(11, 7, bias=False)
            self.act_fn = nn.functional.silu if functional else nn.SiLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = MLP()
            if gemma:
                self.pre_feedforward_layernorm = nn.LayerNorm(7)
                self.post_feedforward_layernorm = nn.RMSNorm(7)
            else:
                self.post_attention_layernorm = nn.RMSNorm(7)

        def forward(self, x):
            if gemma:
                hidden = self.mlp(self.pre_feedforward_layernorm(x))
                return x + self.post_feedforward_layernorm(hidden)
            return x + self.mlp(self.post_attention_layernorm(x))

    return Block().requires_grad_(False)


def hooks(block):
    return [
        (tuple(layer._forward_pre_hooks), tuple(layer._forward_hooks))
        for layer in block.modules()
    ]


@unittest.skipIf(torch is None, "Requires torch")
class SyntheticConfidencePair(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            self.blocks = [
                (g, f, toy_block(g, f)) for g in (False, True) for f in (False, True)
            ]
            self.x = torch.randn(16, 9, 7)
        self.end = torch.arange(16) % 9
        # Each row is one end of two pairs and a write target exactly once.
        edges = torch.tensor([[3, 2], [2, 0], [0, 1], [1, 3]]).repeat(4, 1, 1)
        edges[1::2] = edges[1::2].flip((0, 1))
        self.lookup = (torch.arange(4)[:, None, None] * 4 + edges).reshape(16, 2).T
        a, b = self.lookup
        self.targets = torch.where(torch.tensor([1, 3, 0, 2])[a % 4] == b % 4, a, b)
        self.source = self.x[self.lookup, self.end[self.lookup]]
        self.p = (torch.arange(16) % 9).float() / 8

    def test_endpoints_covariance_and_swap_symmetry(self):
        # Use a pair count different from the intervention's sixteen writes.
        x, p = self.source[:, :9], self.p[:9]
        for gemma, functional, block in self.blocks:
            with self.subTest(gemma=gemma, functional=functional):
                h, direct, recovered = mix(block, x, p, gemma)
                endpoints = block(x)
                for value in (h, direct, recovered):
                    self.assertEqual(value.shape, (9, 7))
                    self.assertEqual(value.dtype, torch.float32)
                    self.assertTrue(
                        torch.allclose(value[0], endpoints[1, 0], atol=1e-5)
                    )
                    self.assertTrue(
                        torch.allclose(value[-1], endpoints[0, -1], atol=1e-5)
                    )
                self.assertTrue(torch.allclose(h, recovered, atol=1e-5))
                self.assertFalse(torch.allclose(h, direct, atol=1e-5))
                swapped = mix(block, x.flip(0), 1 - p, gemma)
                for value, other in zip((h, direct, recovered), swapped, strict=True):
                    self.assertTrue(torch.allclose(value, other, atol=1e-5))
                if gemma:
                    projected = block.mlp(block.pre_feedforward_layernorm(x))
                    delta = torch.lerp(projected[1], projected[0], p[:, None])
                    expected = torch.lerp(
                        x[1], x[0], p[:, None]
                    ) + block.post_feedforward_layernorm(delta)
                else:
                    expected = torch.lerp(endpoints[1], endpoints[0], p[:, None])
                self.assertTrue(torch.allclose(direct, expected, atol=1e-5))

    def test_full_forward_only_changes_answer_positions_and_removes_hooks(self):
        other = torch.ones(self.x.shape[:2], dtype=torch.bool)
        other[torch.arange(16), self.end] = False
        targets = self.targets, self.end[self.targets]
        for gemma, functional, block in self.blocks:
            with self.subTest(gemma=gemma, functional=functional):
                original = {k: v.clone() for k, v in block.state_dict().items()}
                initial_hooks = hooks(block)
                baseline = block(self.x)
                with intervene(block, None, None, None, None, gemma):
                    self.assertEqual(hooks(block), initial_hooks)
                    self.assertTrue(torch.equal(block(self.x), baseline))
                expected = mix(block, self.source, self.p, gemma)[0]
                with intervene(
                    block, self.end, self.lookup, self.targets, self.p, gemma
                ):
                    # Shared activation modules can also run outside the edited layer.
                    block.mlp.act_fn(self.x[:1])
                    actual = block(self.x)
                    block.mlp.act_fn(self.x[:1])
                self.assertEqual(hooks(block), initial_hooks)
                self.assertEqual(actual.shape, baseline.shape)
                self.assertTrue(torch.equal(actual[other], baseline[other]))
                self.assertTrue(torch.allclose(actual[targets], expected, atol=1e-5))
                self.assertFalse(torch.equal(actual[targets], baseline[targets]))
                self.assertTrue(torch.equal(block(self.x), baseline))
                for name, parameter in block.state_dict().items():
                    self.assertTrue(torch.equal(parameter, original[name]))

    def test_interrupted_forward_does_not_leak_hooks(self):
        def stop(module, args):
            raise RuntimeError("synthetic interruption")

        for gemma, _, block in self.blocks:
            baseline = block(self.x)
            with block.mlp.down_proj.register_forward_pre_hook(stop):
                before = hooks(block)
                with (
                    self.assertRaisesRegex(RuntimeError, "synthetic interruption"),
                    intervene(
                        block, self.end, self.lookup, self.targets, self.p, gemma
                    ),
                ):
                    block(self.x)
                self.assertEqual(hooks(block), before)
            self.assertTrue(torch.equal(block(self.x), baseline))

    def test_bad_probabilities_and_repeated_destinations_rejected(self):
        gemma, _, block = self.blocks[0]
        for bad in (float("nan"), -0.1, 1.1):
            p = self.p.clone()
            p[3] = bad
            with self.assertRaises(ValueError):
                mix(block, self.source, p, gemma)
        with (
            self.assertRaises(ValueError),
            intervene(block, self.end, self.lookup, self.targets * 0, self.p, gemma),
        ):
            self.fail("Repeated targets accepted")


class PublishedConfidencePair(unittest.TestCase):
    def test_full_trust_lookup_and_retraction(self):
        import rtm_repair_memodayconfidencepair_data as m

        scores = m.read(9368)["scores"]
        self.assertEqual(scores.shape, (2, 14, 2, 5, 16, 16))
        self.assertEqual(scores.dtype, np.float64)
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_allclose(
            scores[:, 0, :, 4], scores[:, 5, :, 4], atol=1e-4, rtol=0
        )
        # Only the assignment of levels changes in the circulation control.
        np.testing.assert_array_equal(scores[:, 0], scores[:, 11])
        hits = m.read(9369)["hits"]
        self.assertEqual(hits.shape, (2, 14, 128, 6, 5))
        np.testing.assert_array_equal(hits[..., 1], hits[..., 4])
        reproduced = np.asarray(m.read(9370)["reproduced"])
        self.assertGreater(reproduced.size, 0)
        self.assertTrue(reproduced.all())
