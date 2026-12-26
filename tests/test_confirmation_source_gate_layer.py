import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_gate_layer as layer
import torch


class Reader:
    def features(self, z, kind):
        a, b = z.unbind(-1)
        factor = {"hidden": 1, "preMLP": 2, "coefficients": 3}[kind]
        return factor * torch.cat((a * b, a**2 * b), dim=1)


def independent_fit(x, target, batch):
    """Calculate the clipped gradient and Adam moments using NumPy."""
    design = np.column_stack((x, np.ones(len(x))))
    w, first, second = np.zeros((3, 33))
    history = []
    for step, idx in enumerate(batch, start=1):
        a = design[idx]
        y = target[idx]
        logits = a @ w
        loss = np.mean(np.logaddexp(0, logits) - y * logits)
        gradient = a.T @ (1 / (1 + np.exp(-logits)) - y) / len(idx)
        norm = np.linalg.norm(gradient)
        history.append((loss, norm))
        gradient *= min(1, 1 / (norm + 1e-6))
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient**2
        direction = first / (1 - 0.9**step)
        w -= 0.02 * direction / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
    return w, np.array(history)


class GateLayer(unittest.TestCase):
    def setUp(self):
        self.x = torch.linspace(-1, 1, 7 * 16, dtype=torch.float64).reshape(7, 2, 8)
        self.params = layer.live.initialize(33)
        self.reader = Reader()

    def test_masked_write_and_endpoints(self):
        original = self.x.clone()
        full, blank = layer.write_pair(self.x, self.params)
        encoder = self.params[0].detach().numpy()
        for write, mask in ((full, False), (blank, True)):
            x = self.x.numpy().copy()
            if mask:
                x[:, 0, :4] = 0
            x = np.concatenate((x, np.ones((7, 2, 1))), axis=2)
            expected = 0.15 * np.tanh(np.einsum("nai,aij->nja", x, encoder))
            np.testing.assert_allclose(write.numpy(), expected, atol=1e-14, rtol=0)
        self.assertTrue(torch.equal(original, self.x))
        self.assertTrue(torch.equal(full[..., 1], blank[..., 1]))
        self.assertFalse(torch.equal(full[..., 0], blank[..., 0]))
        for v, endpoint in ((0, blank), (1, full)):
            z = layer.blend(full, blank, torch.full((7,), v, dtype=torch.float64))
            torch.testing.assert_close(z, endpoint, rtol=0, atol=1e-14)
        g = torch.linspace(0, 1, 7, dtype=torch.float64, requires_grad=True)
        z = layer.blend(full, blank, g)
        self.assertTrue(torch.equal(z[..., 1], full[..., 1]))
        gradient = torch.autograd.grad(z.sum(), g)[0]
        torch.testing.assert_close(gradient, (full[..., 0] - blank[..., 0]).sum(dim=1))

    def test_controls_match_direct_formulas(self):
        full, _ = layer.write_pair(self.x, self.params)
        a, b = full.numpy().transpose(2, 0, 1)
        write = full.numpy().reshape(len(full), 16) / 0.1
        _, w, bias = [v.detach().numpy() for v in self.params]
        for kind in layer.live.METHODS:
            if kind == "direct":
                h = np.column_stack((a * b / 0.01, (a + b) / (0.1 * np.sqrt(2))))
            elif kind == "main":
                h = np.zeros_like(write)
            else:
                factor = ("hidden", "preMLP", "coefficients").index(kind) + 1
                h = factor * np.column_stack((a * b, a**2 * b))
            features = layer.gate_input(self.reader, full, kind)
            expected = np.column_stack((write, h))
            np.testing.assert_allclose(features.numpy(), expected, atol=1e-14, rtol=0)
            logits = layer.read(self.reader, full, kind, self.params)
            np.testing.assert_allclose(
                logits.numpy(), expected @ w + bias, atol=1e-14, rtol=0
            )

    def test_gate_gradient_reaches_only_new_weights(self):
        full, blank = layer.write_pair(self.x, self.params)
        features = layer.gate_input(self.reader, full, "hidden")
        weights = torch.zeros(33, dtype=torch.float64, requires_grad=True)
        g = layer.gate(features, weights)
        self.assertTrue((g == 0.5).all())
        z = layer.blend(full, blank, g)
        logits = layer.read(self.reader, z, "hidden", self.params)
        logits[:, 1].sum().backward()
        self.assertGreater(weights.grad.abs().max().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.params))

    def test_fit_matches_independent_adam_with_soft_targets_and_clip(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = np.random.default_rng(73)
        x = rng.normal(size=(27, 32))
        x[:, 0] = 7
        target = rng.uniform(0.65, 1, len(x))
        batch = layer.live.batch_indices(len(x), layer.live.SEEDS[1])
        expected, trace = independent_fit(x, target, batch)
        features = torch.tensor(x, requires_grad=True)
        y = torch.tensor(target, requires_grad=True)
        with torch.no_grad():
            weights, history = layer.fit(features, y, batch)
        self.assertFalse(weights.requires_grad)
        self.assertIsNone(features.grad)
        self.assertIsNone(y.grad)
        self.assertEqual(history.shape, (96, 2))
        self.assertAlmostEqual(history[0, 0], np.log(2), places=14)
        self.assertGreater(history[0, 1], 1)
        np.testing.assert_allclose(history, trace, rtol=0, atol=1e-12)
        np.testing.assert_allclose(weights.numpy(), expected, rtol=0, atol=1e-12)
        g = layer.gate(features.detach(), weights)
        p = 1 / (1 + np.exp(-(x @ expected[:-1] + expected[-1])))
        np.testing.assert_allclose(g.numpy(), p, rtol=0, atol=1e-12)

    def test_invalid_shapes_values_and_indices(self):
        full, blank = layer.write_pair(self.x, self.params)
        for invalid in (self.x.float(), self.x[..., :-1], self.x * 2, self.x * np.nan):
            with self.assertRaises(ValueError):
                layer.write_pair(invalid, self.params)
        with self.assertRaises(ValueError):
            layer.gate_input(self.reader, full, "unknown")
        with self.assertRaises(ValueError):
            layer.blend(full, blank, torch.ones(7, dtype=torch.float64) * 1.01)
        f = layer.gate_input(self.reader, full, "main")
        y = torch.zeros(len(f), dtype=torch.float64)
        batch = np.zeros((96, 64), dtype=int)
        for bad in (batch[:, :-1], batch.astype(float), batch - 1, batch + len(y)):
            with self.assertRaises(ValueError):
                layer.fit(f, y, bad)
        with self.assertRaises(ValueError):
            layer.fit(f, y - 0.01, batch)
        with self.assertRaises(ValueError):
            layer.gate(f, torch.zeros(32, dtype=torch.float64))
