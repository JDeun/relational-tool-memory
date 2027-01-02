import unittest

import torch
from rtm_kv_network import bits, cycle, decode, step
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Config,
    Qwen3DecoderLayer,
    Qwen3RotaryEmbedding,
)


class NetworkCheck(unittest.TestCase):
    @torch.no_grad()
    def test_hf_and_patch(self):
        torch.manual_seed(507109902)
        c = Qwen3Config(
            num_hidden_layers=2,
            hidden_size=32,
            intermediate_size=48,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
        )
        c._attn_implementation = "sdpa"
        layers = [Qwen3DecoderLayer(c, i).eval() for i in range(2)]
        ref = torch.randn((2, 11, 32))
        old = ref.clone()
        old[0, 3] += 1
        old[1, 6] -= 1
        pos = torch.arange(11)[None].repeat(2, 1)
        rot = Qwen3RotaryEmbedding(c)(ref, pos)
        mask = torch.ones(2, 11, 11, dtype=torch.bool).tril()
        valid = torch.ones_like(pos, dtype=torch.bool)
        active = pos >= torch.tensor([[3], [6]])
        y, x = old, ref
        for i, layer in enumerate(layers):
            y, cache, _ = step(layer, y, valid, mask, rot)
            z, kv, _ = step(layer, x, active, mask, rot, cache)
            ref = layer(
                ref,
                position_embeddings=rot,
                attention_mask=None,
                position_ids=pos,
                use_cache=False,
            )
            x = z
            torch.testing.assert_close(z[active], ref[active], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(y[~active], ref[~active])
            for a, b in zip(cache, kv, strict=True):
                self.assertGreater(cycle(a, b, active), 0)
                if i == 0:
                    torch.testing.assert_close(
                        a[:, -1], b[:, -1], rtol=1.0e-5, atol=1.0e-6
                    )
                else:
                    self.assertGreater(float((a[:, -1] - b[:, -1]).abs().max()), 1e-5)

    @torch.no_grad()
    def test_branching(self):
        self.assertEqual(
            decode(torch.tensor([[1.0, 3.0], [1.0, 2.0], [6.0, 1.0]])), [1, 0]
        )
        a = torch.tensor([0.0, 2.0])
        b = torch.tensor([-0.0, 2.0])
        self.assertFalse(bits(a, b))
        with self.assertRaises(ValueError):
            cycle(a, b, torch.tensor([False, True]))
