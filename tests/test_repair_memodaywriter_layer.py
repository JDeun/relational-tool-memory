import unittest

import torch
from rtm_repair_memodaywriter_core import init
from rtm_repair_memodaywriter_layer import aligned, decide, write


class Fake(torch.nn.Module):
    def __init__(self, gemma):
        super().__init__()
        self.gemma = gemma
        self.mlp = torch.nn.Tanh()
        self.norm = torch.nn.Identity()
        if gemma:
            self.pre_feedforward_layernorm = self.norm
            self.post_feedforward_layernorm = torch.nn.Tanh()
            self.per_layer_input_gate = torch.nn.Identity()
        else:
            self.post_attention_layernorm = self.norm

    def forward(self, states):
        out = self.mlp(self.norm(states))
        return (
            self.per_layer_input_gate(states + self.post_feedforward_layernorm(out))
            if self.gemma
            else states + out
        )


def through(net, ids):
    x = net.embed(ids)
    return x, net(x)


class TestLayer(unittest.TestCase):
    def test_all_routes(self):
        ids = torch.arange(96).reshape(32, 3)
        pos = torch.arange(32).view(2, 16), torch.arange(32).view(2, 16) % 3
        s = torch.arange(-4.0, 5.0).reshape(9, 1, 1, 1) / 4
        h = {
            k + "_" + name: torch.zeros(16)
            if name == "bias"
            else torch.full((16, 8), val)
            for name, val in zip(
                ("bias", "w", "sd", "loc"), (0.0, 0.2, 1.0, 0.0), strict=True
            )
            for k in ("avgX", "avgZ")
        }
        weights = []
        for i in range(3):
            a, b, v, u = init(8, "cpu")
            weights.append([a, b, v + 0.02 * i, u - 0.1])
        for gem in (True, False):
            block = Fake(gem)
            block.embed = torch.nn.Embedding(96, 8)

            def forward(input_ids, block=block, **kwargs):
                return block(block.embed(input_ids))

            with torch.no_grad():
                raw = aligned(block, gem, through, block, ids, pos, h, weights, s)
                self.assertLess(raw["errors"].max(), 1e-5)
                self.assertEqual(raw["neutral"], 0)
                for arm in range(8):
                    for k in (0, 3, 4, 8):
                        score = decide(
                            forward, block, gem, ids, pos, arm, s[k : k + 1], h, weights
                        )
                        torch.testing.assert_close(
                            score,
                            torch.from_numpy(raw["pred"][arm, k]),
                            rtol=0,
                            atol=1e-5,
                        )
                with (
                    self.assertRaises(RuntimeError),
                    write(block, gem, pos, s[:1], h, weights[0]),
                ):
                    pass
                self.assertFalse(block.norm._forward_pre_hooks)
