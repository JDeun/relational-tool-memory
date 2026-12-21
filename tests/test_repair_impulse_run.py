import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_impulse_run as engine
import torch


class ProbeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Tanh() for _ in range(8))
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=self.layers))
        self.lm_head = torch.nn.Linear(7, 3, bias=False)
        self.requires_grad_(False)
        self.seen = []

    def forward(self, input_ids, use_cache, logits_to_keep):
        h = input_ids
        for module in self.layers:
            h = module(h)
        self.seen.append(h.detach().clone())
        return SimpleNamespace(logits=self.lm_head(h[:, -1:]))


class Intervene(unittest.TestCase):
    def test_tangent_and_prefix(self):
        with torch.random.fork_rng():
            torch.manual_seed(6835)
            model = ProbeModel()
            x = torch.randn(3, 5, 7)
            y, norm, g = engine.gradient(model, x, [0, 1])
            rng = np.random.default_rng(4)
            a = rng.normal(size=(2, 7))
            d = torch.from_numpy(a / np.linalg.norm(a)).float()[None].expand(3, -1, -1)
            out = []
            for s in (1, -1):
                z, n = engine.intervene(
                    model, x, [0, 1], s * 0.001 * d, torch.from_numpy(norm)
                )
                np.testing.assert_array_equal(n, norm)
                out.append((z[:, 0] - z[:, 1]).numpy())
            np.testing.assert_allclose(
                (out[0] - out[1]) / 0.002,
                (g * d.numpy()).sum((1, 2)),
                atol=6e-5,
                rtol=2e-4,
            )
            w = engine.apply(model, x, [0, 1], norm, a)
            self.assertTrue(np.any(w[:, 0] != w[:, 1]))
            self.assertAlmostEqual(float(engine.direction(a).norm()), 0.05, places=6)
            baseline = model(x, False, 1).logits
            np.testing.assert_array_equal(baseline.numpy()[:, 0, :2], y)
            for h in model.seen:
                torch.testing.assert_close(
                    h[:, :-1], model.seen[0][:, :-1], rtol=0, atol=0
                )
            self.assertTrue(all(not layer._forward_pre_hooks for layer in model.layers))

    def test_memory_correction_and_no_test_training(self):
        rng = np.random.default_rng(32)
        g = rng.normal(size=(384, 2, 7))
        p = rng.random((2, 48))
        bad = p.copy()
        bad[:, 0] = 1 - bad[:, 0]
        bank = {
            "p": p,
            "groups": np.arange(48).reshape(12, 4),
            "badP": bad,
            "restoredP": p.copy(),
        }
        z = engine.learn(g, bank, 0)
        self.assertFalse(np.array_equal(z["coef"], z["wrongCoef"]))
        np.testing.assert_array_equal(z["coef"], z["restoredCoef"])
        g[192:] *= -100
        np.testing.assert_array_equal(z["coef"], engine.learn(g, bank, 0)["coef"])
        with self.assertRaises(ValueError):
            engine.fit(g.reshape(96, 2, 2, 2, 7), p[0])
