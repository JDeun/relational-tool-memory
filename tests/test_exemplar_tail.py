"""Synthetic final layers with independent per-request reference writes."""

import json
import unittest
from types import SimpleNamespace

import numpy as np
import rtm_exemplar_tail as tail
import torch


class _MLP:
    def __init__(self):
        self.rows = self.calls = 0
        self.corrupt = None

    def __call__(self, values):
        if torch.is_grad_enabled():
            raise AssertionError("Tail should not build a gradient graph")
        self.rows += values.shape[0] * values.shape[1]
        self.calls += 1
        out = values.square()
        if self.calls == self.corrupt:
            out[0] += 0.125
        return out


def _project(values, residual, gate, name):
    h = residual + values.astype(np.float32) ** 2
    if name == "gemma":
        h = (h + h * gate) * 0.75
    result = h[..., [3, 1]].astype(float)
    return 2 * np.tanh(result / 2) if name == "gemma" else result


def _fixture(name):
    rng = np.random.default_rng(5931)
    d = 6
    identity = torch.nn.Identity()
    block = SimpleNamespace(
        mlp=_MLP(),
        enable_moe_block=False,
        post_feedforward_layernorm=identity,
        hidden_size_per_layer_input=d,
        per_layer_input_gate=identity,
        act_fn=identity,
        per_layer_projection=identity,
        post_per_layer_input_norm=identity,
        layer_scalar=0.75,
    )
    text = SimpleNamespace(layers=[block], norm=identity)
    net = SimpleNamespace(
        model=SimpleNamespace(language_model=text),
        lm_head=SimpleNamespace(weight=torch.eye(d)),
    )
    x = {
        "noteH": rng.normal(size=(40, 4, d)).astype(np.float32),
        "errorH": rng.normal(size=(40, 2, d)).astype(np.float32),
        "mlpInput": rng.normal(size=(40, 4, 2, d)).astype(np.float32),
        "residual": rng.normal(size=(40, 4, 2, d)).astype(np.float32),
        "gate": rng.normal(size=(40, 4, 2, d if name == "gemma" else 0)).astype(
            np.float32
        ),
    }
    # A large transfer-only shift detects centering with any held records.
    x["noteH"][16:] += 15
    x["logits"] = _project(x["mlpInput"], x["residual"], x["gate"], name)
    meta = {"question": {"tokenIds": [3, 1], "softcap": 2 if name == "gemma" else None}}
    return net, x, meta, block.mlp


def _reference(x, name):
    center = sum(v.astype(float) for tool in x["noteH"][:16] for v in tool) / 64
    perm = np.random.default_rng(593102).permutation(len(center))
    expected = np.empty((40, 4, 2, 3, 2, 5, 2))
    for t, i, report in np.ndindex(40, 4, 2):
        e = x["noteH"][t, i] - center
        r = x["errorH"][t, 0].astype(float) - x["errorH"][t, 1]
        e /= np.linalg.norm(e)
        r *= (1 - 2 * report) / np.linalg.norm(r)
        directions = np.array([e + r, e, r, (e + r)[perm], np.zeros_like(e)])
        targets = [j for j in range(4) if j != i]
        h = x["mlpInput"][t, targets].astype(float)
        amplitude = np.linalg.norm(h, axis=-1) / 10
        inputs = h[:, :, None, :] + amplitude[:, :, None, None] * directions
        expected[t, i, report] = _project(
            inputs,
            x["residual"][t, targets, :, None],
            x["gate"][t, targets, :, None],
            name,
        )
    return expected


class ExemplarTail(unittest.TestCase):
    def test_all_roles_targets_displays_and_controls(self):
        for name in ("qwen", "gemma"):
            net, x, meta, mlp = _fixture(name)
            before = {k: v.copy() for k, v in x.items()}
            status, arrays = tail.evaluate(net, name, x, meta)
            json.dumps(status, allow_nan=False)
            self.assertEqual(status["mainRows"], 9600)
            self.assertEqual(status["auditRows"], 960)
            self.assertEqual(status["forwardRows"], mlp.rows)
            self.assertEqual(status["checkedTools"], [0, 39])
            self.assertEqual(status["restored"], 0)
            self.assertLessEqual(status["replayError"], 0.001)
            self.assertGreater(status["tailSeconds"], 0)
            self.assertEqual(set(arrays), {"logits"})
            np.testing.assert_allclose(
                arrays["logits"], _reference(before, name), rtol=1e-6, atol=1e-7
            )
            for k, original in before.items():
                np.testing.assert_array_equal(x[k], original)

    def test_reject_corrupt_swap_or_restore(self):
        # 48 displays use three 16-row calls for each pass.
        for call in (4, 7):
            net, x, meta, mlp = _fixture("qwen")
            mlp.corrupt = call
            with self.assertRaisesRegex(ArithmeticError, "swap or failed restoration"):
                tail.evaluate(net, "qwen", x, meta)

    def test_mismatch_and_bad_dimensions(self):
        net, x, meta, _ = _fixture("gemma")
        with self.assertRaises(ValueError):
            tail.evaluate(net, "gemma", {**x, "noteH": x["noteH"][:39]}, meta)
        x["logits"][0, 0, 1, 1] += 0.0011
        with self.assertRaisesRegex(ArithmeticError, "No-write"):
            tail.evaluate(net, "gemma", x, meta)
