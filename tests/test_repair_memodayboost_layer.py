import unittest

import torch
from rtm_repair_memodayboost_layer import double, fixed
from rtm_repair_memodaywriter_core import init
from rtm_repair_memodaywriter_layer import decide
from test_repair_memodaywriter_layer import Fake, through


class BoostLayer(unittest.TestCase):
    def test_double_vs_compact(self):
        ids = torch.arange(96).reshape(32, 3)
        pos = torch.arange(32).view(2, 16), torch.arange(32).view(2, 16) % 3
        s = torch.tensor([-2.0, 0.0, 2.0]).reshape(3, 1, 1, 1)
        h = {
            k + "_" + name: torch.zeros(16)
            if name == "bias"
            else torch.full((16, 8), val)
            for name, val in zip(
                ("bias", "w", "sd", "loc"), (0.0, 0.2, 1.0, 0.0), strict=True
            )
            for k in ("avgX", "avgZ")
        }
        a, b, v, u = init(8, "cpu")
        weights = fixed([(a, b, v + 0.1, u + 0.05)] * 3)
        self.assertEqual(float(weights[0][-1].abs().max()), 0)
        for gem in (True, False):
            block = Fake(gem)
            block.embed = torch.nn.Embedding(96, 8)

            def forward(input_ids, block=block, **kwargs):
                return block(block.embed(input_ids))

            with torch.no_grad():
                raw = double(block, gem, through, block, ids, pos, h, weights, s)
                self.assertLess(raw["highError"].max(), 1e-5)
                self.assertFalse(raw["delta"][1].any())
                for arm in range(8):
                    for k in range(3):
                        value = decide(
                            forward, block, gem, ids, pos, arm, s[k : k + 1], h, weights
                        )
                        torch.testing.assert_close(
                            value,
                            torch.from_numpy(raw["boost"][arm, k]),
                            rtol=0,
                            atol=1e-5,
                        )
