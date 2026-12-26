"""Small dense Qwen3.5 and Gemma4 tails with no model files or tokenizer."""

import unittest
from types import SimpleNamespace

import torch
from rtm_repair_memolearn_tail import Tail
from torch import nn


class MLP(nn.Linear):
    def forward(self, x):
        if x.ndim != 3:
            raise ValueError("Missing token dimension")
        self.seen = x.detach().clone()
        return super().forward(x).tanh()


class Qwen35(nn.Module):
    def __init__(self):
        super().__init__()
        self.post_attention_layernorm = nn.LayerNorm(5)
        self.mlp = MLP(5, 5)
        self.repeat = False

    def forward(self, x):
        skip = x + x.sin()
        value = self.mlp(self.post_attention_layernorm(skip))
        return skip + (self.mlp(value) if self.repeat else value)


class Gemma4(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.post_attention_layernorm = nn.LayerNorm(5)
        self.pre_feedforward_layernorm = nn.LayerNorm(5)
        self.mlp = MLP(5, 5)
        self.post_feedforward_layernorm = nn.LayerNorm(5)
        self.hidden_size_per_layer_input = width
        self.enable_moe_block = False
        if width:
            self.per_layer_input_gate = nn.Linear(5, width)
            self.act_fn = nn.SiLU()
            self.per_layer_projection = nn.Linear(width, 5)
            self.post_per_layer_input_norm = nn.LayerNorm(5)
        self.register_buffer("layer_scalar", torch.tensor([0.7]))

    def forward(self, x, per_layer_input=None):
        y = x + self.post_attention_layernorm(x.sin())
        hidden = self.mlp(self.pre_feedforward_layernorm(y))
        y = y + self.post_feedforward_layernorm(hidden)
        if self.hidden_size_per_layer_input:
            gate = self.act_fn(self.per_layer_input_gate(y))
            extra = self.per_layer_projection(per_layer_input * gate)
            y = self.post_per_layer_input_norm(extra) + y
        return y * self.layer_scalar


class Network(nn.Module):
    def __init__(self, block, keyword=False):
        super().__init__()
        self.keyword = keyword
        self.embedding = nn.Embedding(11, 5)
        self.model = nn.Module()
        self.model.language_model = text = nn.Module()
        text.layers = nn.ModuleList([block])
        text.norm = nn.Linear(5, 5)
        text.config = SimpleNamespace()
        gemma = isinstance(block, Gemma4)
        if gemma:
            text.config.final_logit_softcapping = 0.3
        self.lm_head = nn.Linear(5, 11, bias=gemma)

    def forward(self, *, input_ids, use_cache, logits_to_keep):
        if use_cache or logits_to_keep != 1:
            raise ValueError("Unexpected request")
        text = self.model.language_model
        x = self.embedding(input_ids)
        if hasattr(self, "keep"):
            x = x[:, -self.keep :]
        block = text.layers[-1]
        if isinstance(block, Gemma4):
            aux = x[..., : block.hidden_size_per_layer_input].cos()
            x = block(x, per_layer_input=aux) if self.keyword else block(x, aux)
        else:
            x = block(x)
        logits = self.lm_head(text.norm(x)[:, -1:])
        if isinstance(block, Gemma4):
            logits = 0.3 * torch.tanh(logits / 0.3)
        return SimpleNamespace(logits=logits)


class Replay(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.x = torch.tensor([[3, 2, 1], [5, 4, 2]])

    def test_shared_gemma_last_only(self):
        net = Network(Gemma4(3))
        t = Tail(net, [7, 1])
        a = t.collect(self.x)
        net.keep = 1
        b = t.collect(self.x)
        for k in a:
            torch.testing.assert_close(a[k], b[k])
        delta = torch.randn_like(b["h"])
        live, _ = t.live(self.x, delta)
        torch.testing.assert_close(
            live, t.project(t.replay(b["h"] + delta, b["skip"], b["aux"]))
        )
        net.keep = 2
        with self.assertRaises(ValueError):
            t.collect(self.x)
        with self.assertRaises(ValueError):
            t.live(self.x, delta)
        q = Network(Qwen35())
        q.keep = 1
        with self.assertRaises(ValueError):
            Tail(q, [7, 1]).collect(self.x)

    def test_replay_and_live(self):
        for block, kw in (
            (Qwen35(), False),
            (Gemma4(3), False),
            (Gemma4(3), True),
            (Gemma4(0), False),
        ):
            with self.subTest(block=type(block).__name__, keyword=kw):
                net = Network(block, kw)
                t = Tail(net, [7, 1])
                r = t.collect(self.x)
                self.assertEqual(set(r), {"h", "skip", "aux", "final", "logits"})
                self.assertEqual(r["aux"].shape, (2, t.aux_width or 1))
                before = block.mlp.seen
                torch.testing.assert_close(before[:, -1], r["h"])
                final = t.replay(r["h"], r["skip"], r["aux"])
                torch.testing.assert_close(final, r["final"])
                torch.testing.assert_close(t.project(final), r["logits"])
                delta = torch.randn_like(r["h"], requires_grad=True)
                expected = t.project(t.replay(r["h"] + delta, r["skip"], r["aux"]))
                expected.sum().backward()
                self.assertGreater(delta.grad.norm().item(), 0)
                self.assertTrue(all(p.grad is None for p in net.parameters()))
                live, norm = t.live(self.x, delta)
                self.assertFalse(live.requires_grad)
                torch.testing.assert_close(live, expected)
                torch.testing.assert_close(before[:, :-1], block.mlp.seen[:, :-1])
                torch.testing.assert_close(
                    norm, (block.mlp.seen - before).flatten(1).norm(dim=1)
                )
                torch.testing.assert_close(t.collect(self.x)["logits"], r["logits"])

    def test_guards_and_cleanup(self):
        block = Qwen35()
        t = Tail(Network(block), [2, 1])
        delta = torch.zeros(2, 5)
        with (
            block.mlp.register_forward_pre_hook(lambda *_: None),
            self.assertRaises(ValueError),
        ):
            t.live(self.x, delta)
        block.repeat = True
        with self.assertRaises(ValueError):
            t.collect(self.x)
        with self.assertRaises(ValueError):
            t.live(self.x, delta)
        block.repeat = False
        r = t.collect(self.x)
        torch.testing.assert_close(t.live(self.x, delta)[0], r["logits"])
        with self.assertRaises(ValueError):
            t.live(self.x, delta[:1])
        with self.assertRaises(ValueError):
            t.replay(r["h"], r["skip"], delta)
        with self.assertRaises(ValueError):
            Tail(Network(block), [1, 1])
        gemma = Gemma4(3)
        gemma.enable_moe_block = True
        with self.assertRaises(ValueError):
            Tail(Network(gemma), [1, 2])
