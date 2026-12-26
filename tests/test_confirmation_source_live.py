import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_live as m
import torch
from test_confirmation_gemma_cross_read import ProbeReader

from research.runtime.rtm_gemma_cross_read import GemmaCrossRead
from research.runtime.rtm_wide_interaction import WideInteraction


class GemmaBlock(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.post_attention_layernorm = block.post_attention_layernorm
        self.pre_feedforward_layernorm = block.pre_feedforward_layernorm
        self.self_attn = torch.nn.Identity()

    def forward(self, x, per_layer_input):
        assert per_layer_input.shape[1] == 1
        output, _ = self.self_attn(x)
        y = x + self.post_attention_layernorm(output)
        return y + self.pre_feedforward_layernorm(y).sin()


class QwenNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.zeros(32, dtype=torch.float64))
        self.eps = 1e-6

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)


class QwenReader:
    """Exercise the real WideInteraction cache against an explicit softmax."""

    def __init__(self, r):
        self.head = r.head
        self.scale = {False: 0.5}
        self.attention = r.attention
        block = torch.nn.Module()
        block.post_attention_layernorm = QwenNorm()
        mlp = block.mlp = torch.nn.Module()
        with torch.random.fork_rng():
            torch.manual_seed(5629)
            mlp.gate_proj = torch.nn.Linear(32, 40, bias=False).double()
            mlp.up_proj = torch.nn.Linear(32, 40, bias=False).double()
            mlp.down_proj = torch.nn.Linear(40, 32, bias=False).double()
        mlp.act_fn = torch.nn.SiLU()
        self.base = SimpleNamespace(
            net=r,
            last=SimpleNamespace(block=block),
            norm=r.norm,
            dictionary=r.dictionary,
            mass=r.mass,
            r=r.x[:, -1] + r.origin,
        )

    def full(self, z):
        r = self.base.net
        layer = self.base.last.block
        mlp = layer.mlp
        y = r.x[:, -1] + self.attention(z)
        u = layer.post_attention_layernorm(y[:, None])[:, 0]
        out = mlp.down_proj(mlp.act_fn(mlp.gate_proj(u)) * mlp.up_proj(u))
        return self.base.norm(y + out) @ self.head.T

    def logits(self, z):
        return self.full(z)


def build(name):
    r = ProbeReader()
    r.model = torch.nn.Identity()
    r.ordinary = lambda: r.x[:, :6, :].reshape(6, -1)
    if name == "gemma":
        r.block = GemmaBlock(r.block)
        r.kw = {"per_layer_input": torch.zeros_like(r.x)}
        loader, obj = "gemma_reader", (r, GemmaCrossRead(r))
    else:
        reader = QwenReader(r)
        loader, obj = "qwen_reader", (reader, WideInteraction(reader))
    with patch.object(m.read, loader, return_value=(*obj, 0, "testing")):
        live = m.Live(name, None, None)
    return live, r.z


class SourceLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(4)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_both_backbones_full_replay_and_gradients(self):
        for name in ("qwen", "gemma"):
            with self.subTest(name=name):
                live, z = build(name)
                x = z.requires_grad_()
                for k in m.KINDS:
                    y = live.features(x, k)
                    self.assertEqual(y.shape, (len(z), 16))
                    self.assertEqual(y.dtype, torch.float64)
                    self.assertTrue(y.requires_grad)
                    g = torch.autograd.grad(y.square().sum(), x)[0]
                    self.assertTrue(g.isfinite().all())
                    self.assertTrue((g.abs().sum((0, 1)) > 0).all())
                result = live.finish(x)
                json.dumps(result, allow_nan=False)
                self.assertEqual(result["ordinary"], [6, 0])
                self.assertEqual(result["hiddenBlockRows"], 3 * len(z))
                for k in m.KINDS:
                    self.assertLess(result["gradient"][k]["relative"], 1e-5)
                    self.assertLess(result["cacheRaw"][k], 1e-11)
                    self.assertEqual(result["timing"][k]["calls"], 1)
                self.assertLess(max(result["fullNormalized"].values()), 1e-10)
                self.assertFalse(any(p.requires_grad for p in live.block.parameters()))

    def test_rms_and_off(self):
        z = torch.from_numpy(np.random.default_rng(550901).normal(0, 0.1, (512, 8, 2)))
        for name in ("gemma", "qwen"):
            live, _ = build(name)
            for k in m.KINDS:
                self.assertAlmostEqual(float(live.features(z, k).square().mean()), 1.0)
                if k != "write":
                    for mask in ([0, 1], [1, 0]):
                        self.assertLess(
                            float(live.features(z * z.new_tensor(mask), k).abs().max()),
                            1e-10,
                        )
            with torch.inference_mode():
                live.finish(z[:1] * 0)

    def test_real_recurrence_and_patch_cleanup(self):
        live, z = build("gemma")
        attention = live.block.self_attn
        before = attention.forward
        x = z.requires_grad_()
        first = live.features(x, "hidden")
        second = live.features(first.reshape_as(z) * 0.01, "hidden")
        second.square().sum().backward()
        self.assertGreater(float(x.grad.norm()), 0)
        self.assertEqual(before, attention.forward)
        with (
            patch.object(live.block, "forward", side_effect=RuntimeError("fail")),
            self.assertRaisesRegex(RuntimeError, "fail"),
        ):
            live.features(x, "hidden")
        self.assertNotIn("forward", vars(attention))
        self.assertEqual(before, attention.forward)
        self.assertNotIn("output", vars(live.reader))

    def test_reject_invalid_writes_and_changed_ordinary_logits(self):
        live, z = build("qwen")
        for bad in (z[:0], z[:, :, :1], z.float(), z * torch.nan):
            with self.assertRaises(ValueError):
                live.features(bad, "write")
        with self.assertRaises(ValueError):
            live.features(z, "other")
        live.ordinary = lambda: live.before + 1.0
        with self.assertRaisesRegex(ArithmeticError, "Ordinary"):
            live.finish(z)
        self.assertFalse(live.block.post_attention_layernorm._forward_pre_hooks)


if __name__ == "__main__":
    unittest.main()
