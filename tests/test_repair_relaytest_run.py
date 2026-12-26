"""Test the write bound, read location, and hook lifetime without a model."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_relaytest_run as app
import torch
from torch import nn


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity() for _ in range(4)])
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=self.layers))
        self.lm_head = nn.Identity()

    def forward(self, input_ids, **kwargs):
        x = torch.zeros((*input_ids.shape, 4))
        x[:, :, 2] = 1
        for i, layer in enumerate(self.layers):
            if i == getattr(
                self.model.language_model, "first_kv_shared_layer_idx", -1
            ) and isinstance(kwargs["logits_to_keep"], int):
                x = x[:, -1:]
            x = layer(x)
            if i == 1:
                x = x * 2
            if i == 2:
                x = x.clone()
                x[:, :, 0] *= -1
        return SimpleNamespace(logits=self.lm_head(x))


class RelayTest(unittest.TestCase):
    def test_projection(self):
        axes = torch.eye(4)[:2]
        slot = torch.tensor([[0.03, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
        proposal = torch.tensor([[0.04, 0.04, 0.0, 0.0], [-0.04, 0.04, 0.0, 0.0]])
        adj = app.adjust(slot, proposal, axes, "project")
        self.assertTrue((adj.norm(dim=1) <= 0.080001).all())
        torch.testing.assert_close(
            (adj + torch.nn.functional.normalize(slot, dim=-1))[0, :2], proposal[0, :2]
        )
        torch.testing.assert_close(adj[:, 2:], torch.zeros(2, 2))
        for mode in ("blank", "off"):
            self.assertEqual(app.adjust(slot, proposal, axes, mode).abs().sum(), 0)
        with self.assertRaises(ValueError):
            app.adjust(slot, proposal, axes, "bad")

    def test_capture(self):
        self.check_capture(False)
        self.check_capture(True)

    def check_capture(self, shared):
        model = Network()
        if shared:
            model.model.language_model.first_kv_shared_layer_idx = 1
        adapter = app.before.StatusAdapter(np.eye(4)[:2], 0.05)
        ledger = app.layer.Evidence(adapter.unit)
        ledger.load([[1, 1, 1]])
        tokens = torch.ones((1, 6), dtype=torch.long)
        with (
            patch.object(app.before.prev.base, "block", return_value=0),
            patch.object(
                app.source, "positions", return_value=torch.tensor([[0, 1, 2]])
            ),
            patch.object(
                app.before.checkpoint, "batches", return_value=[([0], tokens)]
            ),
        ):
            result = app.capture(
                model, None, [0, 1], np.array(["q"]), "cpu", adapter, ledger, "project"
            )
        self.assertTrue((result["Plane"] > 0).all())
        self.assertAlmostEqual(result["Change"][0], 0.08, places=6)
        self.assertTrue(all(not x._forward_pre_hooks for x in model.modules()))
