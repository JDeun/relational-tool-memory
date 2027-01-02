"""Synthetic frozen tails with known derivatives, gate and softcap effects."""

import json
import unittest
from types import SimpleNamespace

import numpy as np
import rtm_reliance_tail as tail
import torch


class _Layer:
    def __init__(self):
        self.grad_rows = self.rows = 0
        self.corrupt = None

    def __call__(self, h):
        out = h + h.square() * 0.125
        if torch.is_grad_enabled():
            self.grad_rows += h.shape[0] * h.shape[1]
        else:
            if self.rows == self.corrupt:
                out[0] += 0.25
            self.rows += h.shape[0] * h.shape[1]
        return out


def _analytic(name, h, r, gate):
    h = h.astype(np.float32)
    hidden = r + (h + h**2 * 0.125)
    derivative = np.array([0, -1, 0, 1, 0]) * (1 + h.astype(float) / 4)
    if name == "gemma":
        hidden = (hidden + hidden * gate) * 0.75
        derivative *= 0.75 * (1 + gate.astype(float))
        derivative *= 1 - np.tanh(hidden.astype(float) / 2) ** 2
        hidden = 2 * np.tanh(hidden.astype(float) / 2)
    return hidden[..., [3, 1]], derivative


def _fixture(name):
    rng = np.random.default_rng(594102)
    layer = _Layer()
    identity = torch.nn.Identity()
    block = SimpleNamespace(
        mlp=layer,
        enable_moe_block=False,
        post_feedforward_layernorm=identity,
        hidden_size_per_layer_input=5,
        per_layer_input_gate=identity,
        act_fn=identity,
        per_layer_projection=identity,
        post_per_layer_input_norm=identity,
        layer_scalar=0.75,
    )
    text = SimpleNamespace(layers=[block], norm=identity)
    net = SimpleNamespace(
        model=SimpleNamespace(language_model=text),
        lm_head=SimpleNamespace(weight=torch.eye(5)),
    )
    h = rng.uniform(-1, 1, (64, 4, 2, 5)).astype(np.float32)
    residual = rng.normal(size=h.shape).astype(np.float32)
    gate = rng.random(h.shape).astype(np.float32)
    if name == "qwen":
        gate = gate[..., :0]
    logits, _ = _analytic(name, h, residual, gate)
    x = {"mlpInput": h, "residual": residual, "gate": gate, "logits": logits}
    meta = {"question": {"tokenIds": [3, 1], "softcap": 2 if name == "gemma" else None}}
    related = rng.uniform(-1, 1, (64, 4, 3))
    related[:, 0] = [0, -1, 1]
    return net, x, meta, related, layer


def _reference(name, x, related, direction, k, scale):
    perm = np.random.default_rng(594102).permutation(5)
    step = np.empty((64, 4, 2, 3, 2))
    result = np.empty((*step.shape, 5, 2))
    for t, i, report, order in np.ndindex(64, 4, 2, 2):
        targets = [j for j in range(4) if j != i]
        target = x["mlpInput"][t, targets, order].astype(float)
        sign = 1 if report == order else -1
        cap = np.linalg.norm(target, axis=-1) / 10
        signed = sign * scale / k
        shift = np.clip(signed * related[t, i], -cap, cap)
        step[t, i, report, :, order] = shift
        joint = shift[:, None] * direction
        unit = np.clip(signed, -cap, cap)[:, None] * direction
        offsets = np.stack([joint, joint[:, perm], unit, -joint, 0 * joint], axis=1)
        result[t, i, report, :, order], _ = _analytic(
            name,
            target[:, None] + offsets,
            x["residual"][t, targets, order, None],
            x["gate"][t, targets, order, None],
        )
    return result, step


class RelianceTail(unittest.TestCase):
    def test_all_roles_differential_and_budget(self):
        for name in ("qwen", "gemma"):
            net, x, meta, related, layer = _fixture(name)
            status, raw = tail.evaluate(net, name, x, meta, related)
            json.dumps(status, allow_nan=False)
            self.assertEqual(status["checkedTools"], [40, 63])
            self.assertEqual(status["restored"], 0)
            self.assertLessEqual(status["replayError"], 0.001)
            self.assertEqual(status["mainRows"], 15360)
            self.assertEqual(status["auditRows"], 960)
            self.assertEqual(status["forwardRows"], layer.rows)
            self.assertEqual(status["gradientRows"], layer.grad_rows)
            self.assertEqual(status["totalRows"], 16832)
            self.assertGreater(min(status["gradientSeconds"], status["tailSeconds"]), 0)
            _, grad = _analytic(name, x["mlpInput"], x["residual"], x["gate"])
            import rtm_reliance_audit as audit

            self.assertGreater(audit.state_cycle(raw), 0)
            bad = raw["exchangeTrace"].copy()
            bad[1, 2, 0, 0, 0, 0, 0, 0] += 1
            with self.assertRaises(AssertionError):
                audit.state_cycle(dict(raw, exchangeTrace=bad))
            self.assertEqual(raw["grad"].dtype, np.float32)
            np.testing.assert_allclose(grad, raw["grad"], atol=4e-7, rtol=1e-6)
            train = grad[:16].reshape(128, 5)
            d = sum(g / np.linalg.norm(g) for g in train)
            d /= np.linalg.norm(d)
            np.testing.assert_allclose(raw["direction"], d, atol=1e-7)
            k = np.median(train @ d)
            self.assertAlmostEqual(float(raw["sensitivity"]), k, places=6)
            self.assertEqual(raw["projected"].dtype, np.float64)
            np.testing.assert_allclose(raw["projected"], grad @ d, atol=1e-6)
            y = x["logits"][:16].astype(float)
            margin = (y[:, :, 0, 0] - y[:, :, 0, 1] + y[:, :, 1, 1] - y[:, :, 1, 0]) / 2
            scale = np.linalg.norm(margin) / 8
            self.assertAlmostEqual(float(raw["scale"]), scale)
            expected, steps = _reference(
                name, x, related, raw["direction"], raw["sensitivity"], scale
            )
            np.testing.assert_allclose(raw["step"], steps, atol=1e-12)
            np.testing.assert_allclose(raw["logits"], expected, atol=1e-6)
            np.testing.assert_array_equal(raw["step"][:, :, 0], -raw["step"][:, :, 1])
            np.testing.assert_array_equal(raw["step"][:, 0, :, 0], 0)

    def test_held_gradients_never_enter_training(self):
        net, x, meta, related, _ = _fixture("qwen")
        _, first = tail.evaluate(net, "qwen", x, meta, related)
        x["mlpInput"][16:, :, :, 1] += 8
        x["logits"], _ = _analytic("qwen", x["mlpInput"], x["residual"], x["gate"])
        _, second = tail.evaluate(net, "qwen", x, meta, related)
        for key in ("direction", "scale", "sensitivity"):
            np.testing.assert_array_equal(first[key], second[key])
        self.assertFalse(np.array_equal(first["projected"], second["projected"]))
        np.testing.assert_array_equal(first["logits"][:16], second["logits"][:16])

    def test_bad_inputs_or_corrupt_replays(self):
        net, x, meta, related, _ = _fixture("qwen")
        with self.assertRaises(ValueError):
            tail.evaluate(net, "qwen", x, meta, related * 1.01)
        x["logits"][63, 3, 1, 0] += 0.002
        with self.assertRaisesRegex(ArithmeticError, "No-write"):
            tail.evaluate(net, "qwen", x, meta, related)
        for replay in (41, 42):
            net, x, meta, related, layer = _fixture("qwen")
            layer.corrupt = 240 * replay
            with self.assertRaisesRegex(ArithmeticError, "exchange or restoration"):
                tail.evaluate(net, "qwen", x, meta, related)
