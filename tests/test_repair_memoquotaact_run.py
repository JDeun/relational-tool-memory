import unittest
from types import SimpleNamespace

import numpy as np
import torch
from rtm_repair_memoquotaact_run import experiment, p


class Char:
    def __call__(self, s, add_special_tokens=False):
        return SimpleNamespace(input_ids=list(map(ord, s)))

    def decode(self, v):
        return "".join(map(chr, v))


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(
                layers=[torch.nn.Identity() for _ in range(3)]
            )
        )
        self.embed = torch.nn.Embedding(128, 12)
        self.lm_head = torch.nn.Linear(12, 128)

    def forward(self, input_ids, **kw):
        h = self.model.language_model.layers[1](self.embed(input_ids))
        return SimpleNamespace(logits=self.lm_head(h.mean(1, keepdim=True)))


class TrainingTest(unittest.TestCase):
    def test_frozen_model(self):
        torch.set_num_threads(1)
        net = Tiny().eval().requires_grad_(False)
        d = p.io.load(p.DEST, p.PINS[8041])
        view = p.public(d)
        view["general"] = ["word", "yes"]
        state = experiment(net, Char(), view, "cpu")
        self.assertTrue(np.isfinite(state["loss"]).all())
        self.assertTrue((state["grad"] > 0).all())
        self.assertEqual(state["pred"].shape, (64, 10, 2))
        self.assertEqual(state["generalError"], 0.0)
        self.assertEqual(state["restoreError"], 0.0)
        self.assertTrue(all(v.grad is None for v in net.parameters()))
        self.assertFalse(net.lm_head._forward_pre_hooks)
        self.assertFalse(net.model.language_model.layers[1]._forward_pre_hooks)
        self.assertTrue((state["tokens"][66] == state["tokens"][67]).all())
