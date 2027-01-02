import unittest
from types import SimpleNamespace

import numpy as np
import torch
from rtm_repair_memolane_run import capture


class Char:
    eos_token_id = 0

    def __call__(self, s, add_special_tokens=False):
        return SimpleNamespace(input_ids=list(map(ord, s)))

    def decode(self, v, **kw):
        return "".join(map(chr, v))


class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(
                layers=[torch.nn.Identity() for _ in range(3)]
            )
        )

    def forward(self, input_ids, **kw):
        h = self.model.language_model.layers[1](input_ids.float().unsqueeze(-1))
        v = torch.zeros(len(h), 1, 2)
        v[:, 0, 0] = h.sum(1).squeeze(-1)
        return SimpleNamespace(logits=v)


class RunChecks(unittest.TestCase):
    def test_complete_pairs_and_slot(self):
        d = {
            "left": ["x"] * 32,
            "right": np.array([["\nx", "\nyy"]] * 32),
            "fresh": [0, 1] * 16,
        }
        z = capture(Network(), Char(), d, "cpu")
        np.testing.assert_array_equal(z["contrast"][:, :, 0], 0)
        np.testing.assert_array_equal(z["contrast"][:, :, 1:], 1)
        np.testing.assert_array_equal(z["restore"], 0)
        np.testing.assert_array_equal(z["length"], 1)
        self.assertEqual(z["suffix"].shape, (32, 2, 3))
        self.assertEqual(z["block"], 1)
