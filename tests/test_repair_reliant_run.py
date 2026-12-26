import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_reliant_run as r
import torch


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(
                layers=[torch.nn.Identity() for _ in range(6)], norm=torch.nn.Identity()
            )
        )
        self.lm_head = torch.nn.Linear(6, 6, bias=False)
        self.lm_head.weight.data.copy_(torch.eye(6))

    def forward(self, input_ids, **kw):
        x = torch.nn.functional.one_hot(input_ids % 6, 6).float()
        for layer in self.model.language_model.layers:
            x = layer(x + x.cumsum(1) * 0.01)
        return SimpleNamespace(logits=x)


def tok(text, add_special_tokens=True):
    return SimpleNamespace(
        input_ids=([0] if add_special_tokens else []) + [5 if text == "?" else 3]
    )


class Run(unittest.TestCase):
    def test_full_synthetic_capture(self):
        net = Net()
        route = np.repeat(list(np.ndindex(8, 2)), 8, axis=0)
        gram = np.tile(np.eye(4), (16, 4, 1, 1))
        data = {
            "history": ["H"] * 64,
            "order": 4 * (route @ np.array([2, 1]))[:, None] + np.arange(4),
            "receipt": np.tile([1, 1, -1, -1], 16),
            "variant": np.arange(64) % 2,
            "route": route,
            "gram": gram,
            "cross": np.tile([1.0, 0.0, 0.0, 0.0], (128, 4, 1)),
            "query": ["Q"] * 128,
            "description": np.full((8, 2), "op"),
            "intro": "ab",
            "context": "ab",
            "request": "ab",
            "tail": "ab",
        }
        raw = r.capture(net, tok, [1, 2], data, "cpu")
        self.assertEqual(raw["logits"].shape, (13, 128, 2, 2))
        np.testing.assert_array_equal(raw["logits"][5], raw["logits"][12])
        np.testing.assert_array_equal(raw["strength"][5], 1)
        np.testing.assert_array_equal(raw["strength"][6], -1)
        self.assertTrue((raw["lateDelta"][3] > 0).all())
        self.assertFalse(raw["delta"][3].any())
        self.assertFalse(raw["lateDot"][:3].any())
        self.assertFalse(
            any(layer._forward_pre_hooks for layer in net.model.language_model.layers)
        )
