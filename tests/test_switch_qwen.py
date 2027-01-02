import unittest

import torch
from switch_qwen import Reader
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Config,
    Qwen3DecoderLayer,
    Qwen3RotaryEmbedding,
)


class ReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(490301001)
        c = Qwen3Config(
            hidden_size=48,
            intermediate_size=72,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=12,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )
        c._attn_implementation = "sdpa"
        layer = Qwen3DecoderLayer(c, 0).eval().requires_grad_(False)
        x = torch.randn(8, 13, 48)
        x[:, :4] = x[:1, :4].clone()
        ends = torch.tensor([12, 8, 10, 6, 9, 10, 9, 11])
        rot = Qwen3RotaryEmbedding(c)(x, torch.arange(13)[None])
        cls.reader = Reader(layer, x, ends, rot, 3, torch.randn(2, 48), torch.ones(48))

    def test_hook(self):
        r = self.reader
        idx = torch.arange(40) % 8
        z = torch.randn(40, 8)
        torch.testing.assert_close(
            r.hook(z, idx), r.logits(z, idx), atol=3e-5, rtol=3e-5
        )
        torch.testing.assert_close(
            r.hook(0 * z, idx), r.prior[idx], atol=3e-5, rtol=3e-5
        )
        self.assertFalse(r.layer.self_attn.v_proj._forward_hooks)

    def test_derivative(self):
        r = self.reader
        i = torch.arange(8)
        z = torch.zeros(8, 8, requires_grad=True)
        grad = torch.autograd.grad(r.logits(z, i).sum(), z)[0]
        self.assertTrue(torch.all(grad.norm(dim=1) > 1e-5))
        torch.testing.assert_close(
            r.basis @ r.basis.T,
            torch.eye(8) * r.info["scale"] ** 2,
            atol=2e-5,
            rtol=2e-5,
        )

    def test_disjoint_toy_cases(self):
        import numpy as np
        from switch_episodes import build
        from switch_trial import study

        rng = np.random.default_rng(490301003)
        group = [
            {
                "name": "toy",
                "offset": i,
                "block": rng.integers(97, 102, size=2048, dtype=np.uint8).tobytes(),
            }
            for i in range(48)
        ]
        train = build(rng, group[:32], 16)
        held = build(rng, group[32:], 8)
        a = study(self.reader, train, held, 490301004)
        b = study(self.reader, train, (held[0], None, None, held[3], None), 490301004)
        for method in ("inside", "late"):
            np.testing.assert_array_equal(a[method]["natural"], b[method]["natural"])
            np.testing.assert_array_equal(
                a[method]["exchange"]["swap"], b[method]["exchange"]["swap"]
            )
        np.testing.assert_allclose(
            a["inside"]["hook"], a["inside"]["natural"], rtol=1e-4, atol=1e-4
        )
