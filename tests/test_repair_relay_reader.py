"""Small differentiable blocks exercising the two relay cache layouts."""

import unittest
from types import SimpleNamespace

import torch
from rtm_repair_relay_reader import Relay
from rtm_repair_relay_run import directions
from torch import nn


def eager_attention_forward(module, q, k, v, mask):
    """Four query heads share two KV heads, with two values per head."""
    k, v = (x.repeat_interleave(2, dim=1) for x in (k, v))
    w = (q @ k.transpose(-2, -1) / 2**0.5 + mask).softmax(-1)
    return (w @ v).transpose(1, 2), w


class Attention(SimpleNamespace):
    """Keep eager dispatch in this module, as it is in Transformers."""


class Block(nn.Module):
    def __init__(self, shared):
        super().__init__()
        self.self_attn = Attention(
            config=SimpleNamespace(_attn_implementation="eager"),
            is_kv_shared_layer=shared,
            layer_type="full_attention",
        )
        self.mlp = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 8))
        self.post_attention_layernorm = nn.LayerNorm(8)
        if shared:
            self.enable_moe_block = False
            self.pre_feedforward_layernorm = nn.LayerNorm(8)
            self.post_feedforward_layernorm = nn.LayerNorm(8)
            self.hidden_size_per_layer_input = 3
            self.per_layer_input_gate = nn.Linear(8, 3)
            self.act_fn = nn.SiLU()
            self.per_layer_projection = nn.Linear(3, 8)
            self.post_per_layer_input_norm = nn.LayerNorm(8)
            self.layer_scalar = 0.9

    def forward(
        self,
        x,
        per_layer_input=None,
        shared_kv_states=None,
        position_embeddings=None,
        attention_mask=None,
        **kwargs,
    ):
        if position_embeddings is not None:
            q = (
                x.unflatten(-1, (4, 2)).transpose(1, 2)
                * position_embeddings[0][:, None]
            )
            if shared_kv_states is None:
                k, v = q.chunk(2, 1)
            else:
                k, v = shared_kv_states["full_attention"]
            out, self.weights = eager_attention_forward(
                self.self_attn, q, k, v, attention_mask
            )
            self.values = v
            x = x + out.flatten(2)
        if per_layer_input is None:
            return x + self.mlp(self.post_attention_layernorm(x))
        x = x + self.post_feedforward_layernorm(
            self.mlp(self.pre_feedforward_layernorm(x))
        )
        z = self.act_fn(self.per_layer_input_gate(x)) * per_layer_input
        return (
            x + self.post_per_layer_input_norm(self.per_layer_projection(z))
        ) * self.layer_scalar


class Fixture(nn.Module):
    def __init__(self, shared, last_only=False, incomplete=False):
        super().__init__()
        self.shared, self.last_only, self.incomplete = shared, last_only, incomplete
        self.embedding = nn.Embedding(16, 8)
        self.layers = nn.ModuleList([Block(shared), Block(shared)])
        self.norm = nn.LayerNorm(8)
        self.lm_head = nn.Linear(8, 12)
        text = SimpleNamespace(
            layers=self.layers,
            norm=self.norm,
            config=SimpleNamespace(final_logit_softcapping=3.0),
        )
        self.model = SimpleNamespace(language_model=text)

    def forward(self, input_ids, **kwargs):
        x = self.embedding(input_ids)
        length = x.size(1)
        pos = torch.arange(1, length + 1).view(1, -1, 1).to(x) / length
        mask = x.new_full((1, 1, length, length), -1e6).triu(1)
        # Shared KV and both layer-specific inputs predate the relation write.
        ple = x[..., :3].sin() if self.shared else None
        shared = None
        if self.shared:
            states = x.unflatten(-1, (4, 2)).transpose(1, 2)
            if self.incomplete:
                states = states[:, :, :-1]
            shared = {"full_attention": states.chunk(2, 1)}
        x = self.layers[0](x, ple)
        if self.last_only:
            x, ple, pos, mask = x[:, -1:], ple[:, -1:], pos[:, -1:], mask[..., -1:, :]
        x = self.layers[1](
            x,
            ple,
            shared_kv_states=shared,
            position_embeddings=(pos, pos),
            attention_mask=mask,
        )
        y = self.lm_head(self.norm(x[:, -1:]))
        return SimpleNamespace(logits=3 * (y / 3).tanh())


class TestRelay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def make(self, shared, last_only=False, incomplete=False):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            net = Fixture(shared, last_only, incomplete).eval().requires_grad_(False)
        tokens = torch.arange(14).reshape(2, 7)
        span = torch.tensor(
            [[0, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0]], dtype=torch.bool
        )
        return Relay(
            net,
            "gemma" if shared else "qwen",
            tokens,
            torch.stack([span, span.flip(0)]),
            [4, 1],
        )

    def test_replay_and_gradient(self):
        for shared, last_only in ((False, False), (True, False), (True, True)):
            with self.subTest(shared=shared, last_only=last_only):
                reader = self.make(shared, last_only)
                self.assertEqual(reader.kv_shape, (2, 2, 7 if shared else 6, 2))
                rms = reader.last.values.norm(dim=-1).square().mean(-1).sqrt()
                torch.testing.assert_close(
                    reader.value_scale, rms.repeat_interleave(2, dim=1)
                )
                r = torch.sin(reader.x).requires_grad_()
                e = torch.linspace(-1, 1, 32).reshape(2, 2, 4, 2).requires_grad_()
                zero = reader.read(0 * r, 0 * e)[0]
                torch.testing.assert_close(zero, reader.base)
                short, full = reader.read(r, e), reader.live(r, e)
                for left, right in zip(short, full, strict=True):
                    torch.testing.assert_close(left, right)
                w = reader.last.weights[:, :, -1]
                mass = torch.stack([w[:, :, 1:3].sum(-1), w[:, :, 4]], dim=1)
                torch.testing.assert_close(
                    short[1], torch.stack([mass[0], mass[1].flip(0)])
                )
                direct_grad = torch.autograd.grad(full[0].sum(), (r, e))
                replay_grad = torch.autograd.grad(short[0].sum(), (r, e))
                for left, right in zip(direct_grad, replay_grad, strict=True):
                    self.assertGreater(left.norm().item(), 0)
                    torch.testing.assert_close(left, right)
                fixed = reader.read(r, e, fixed=torch.zeros_like(short[1]))
                torch.testing.assert_close(fixed[1], short[1])
                torch.testing.assert_close(fixed[0], reader.read(r, 0 * e)[0])
                self.assertFalse(torch.allclose(fixed[0], short[0]))

    def test_incomplete_shared_keys(self):
        original = eager_attention_forward
        with self.assertRaisesRegex(ValueError, "attention layout"):
            self.make(True, last_only=True, incomplete=True)
        self.assertIs(original, eager_attention_forward)

    def test_last_query_keeps_the_full_shared_context(self):
        full, last = self.make(True), self.make(True, last_only=True)
        self.assertEqual(full.last.weights.shape[-2:], (7, 7))
        self.assertEqual(last.last.weights.shape[-2:], (1, 7))
        for key in ("base", "x", "value_scale"):
            torch.testing.assert_close(getattr(full, key), getattr(last, key))

    def test_direction_scales_and_order(self):
        reader = self.make(True, last_only=True)
        order = torch.tensor([0, 1])
        r, e, slope = directions(reader, order)
        rev_r, rev_e, rev_slope = directions(reader, 1 - order)
        torch.testing.assert_close(r.norm(dim=-1), reader.x.norm(dim=-1) * 0.05)
        torch.testing.assert_close(
            e.norm(dim=-1), reader.value_scale[:, None].expand(-1, 2, -1) * 0.05
        )
        torch.testing.assert_close(rev_r, r)
        torch.testing.assert_close(rev_e, -e)
        torch.testing.assert_close(rev_slope, slope * torch.tensor([1, -1]))
