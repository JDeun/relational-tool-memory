import unittest

import rtm_qwen3_stream as stream
import torch
from rtm_bfcl_forward import gather, step


class ForwardTest(unittest.TestCase):
    @torch.no_grad()
    def test_separate_suffix(self):
        torch.manual_seed(17)
        config = stream.Qwen3Config(
            vocab_size=50,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=60,
            num_hidden_layers=3,
            max_position_embeddings=64,
            rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
        )
        config._attn_implementation = "sdpa"
        layers = [stream.Qwen3DecoderLayer(config, i).eval() for i in range(3)]
        rotary = stream.Qwen3RotaryEmbedding(config)
        x = torch.randn(2, 8, 32)
        ends = torch.tensor([4, 7])
        base = x.clone()
        changed = torch.randn(2, 4, 32)
        changed[:, 0] = x[torch.arange(2), ends]
        independent = changed.clone()
        for layer in layers:
            x, changed = step(layer, rotary, x, ends, changed)
        for i, t in enumerate(ends.tolist()):
            for j in range(4):
                y = base[i : i + 1, : t + 1].clone()
                y[0, t] = independent[i, j]
                for layer in layers:
                    y, _ = step(layer, rotary, y, torch.tensor([t]))
                torch.testing.assert_close(changed[i, j], y[0, t], rtol=1e-5, atol=1e-5)
        answer = gather([([0, 1], ends, x)], 2, 32)
        torch.testing.assert_close(answer, changed[:, 0], rtol=1e-5, atol=1e-5)
