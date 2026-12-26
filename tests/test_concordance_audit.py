"""Synthetic errors in shuffled signal traces and gradient-aligned writes."""

import json
import unittest

import numpy as np
import rtm_concordance_audit as audit
from test_retrieval_audit import fixture as retrieval_fixture


def fixture(name):
    x, v, m, _ = retrieval_fixture(name)
    rng = np.random.default_rng(5922)
    d = 11
    contrast = rng.normal(size=d)
    contrast /= np.linalg.norm(contrast)
    x["practice"] = np.array([f"example {i}" for i in range(128)])
    x["gradientMask"] = rng.permutation(128) < 64
    x[name + "heading"] = x.pop(name + "Header")
    del x[name + "Theta"]
    x[name + "theta"] = np.array([0.23, -0.04, 0.06])
    x[name + "contrast"] = contrast
    x[name + "normal"] = np.array([0.03, 0.11, 1.2])
    x[name + "size"] = np.array([0.8, 0.6, 0.33, 0.87])
    x[name + "residual"] = np.array([0.23, 0.45, 0.57, -0.25])
    x[name + "proxy"] = np.array([0.62, -0.26])

    v["keys"] = rng.normal(size=(56, d)).astype(np.float32)
    v["lastH"] = rng.normal(size=(224, d)).astype(np.float32)
    v["grad"] = rng.normal(size=(64, d)).astype(np.float32)
    v["grad"][:, 0] += 2.0
    v["gradLengths"] = rng.integers(4, 20, 64)
    v["gradTokens"] = rng.integers(0, 2000, size=v["gradLengths"].sum())
    v["gradLogits"] = rng.normal(size=(64, 2)).astype(np.float32)
    g = v["grad"].astype(float)
    mean = (g / np.linalg.norm(g, axis=1, keepdims=True)).mean(axis=0)
    v["direction"] = (mean / np.linalg.norm(mean)).astype(np.float32)
    v["sensitivity"] = np.median(g @ v["direction"].astype(float))

    trace = np.empty((224, 2, 7))
    segments = np.split(v["margins"], v["lengths"].cumsum()[:-1])
    for i, segment in enumerate(segments):
        state = v["lastH"][i].astype(float)
        length = np.linalg.norm(state)
        cosine = (state @ contrast) / length
        c = np.clip((cosine - 0.03) / 0.11, -3, 3)
        active = segment[: v["counts"][i, 0]].astype(float)
        for role, sign in enumerate((1, -1)):
            gap = np.arctanh(np.clip(sign * active, -0.999999, 0.999999))
            z = np.dot([gap[2:].mean(), gap[:2].mean(), gap[-1]], x[name + "theta"])
            t = np.tanh(z)
            f = np.array([t, t * abs(t), t * abs(c), t * c**2])
            fit = (f / x[name + "size"]) @ x[name + "residual"]
            u = 1.2 * np.clip(fit, -1, 1)
            b = 0.62 - 0.26 * c
            request = u + (sign - 1) * b
            step = np.clip(request / v["sensitivity"], -0.05 * length, 0.05 * length)
            trace[i, role] = [z, cosine, c, u, b, request, step]
    v["roleTrace"] = trace
    v["signal"] = trace[:, 0, 0].copy()
    return x, v, m


class ConcordanceAudit(unittest.TestCase):
    def test_complete_replay_both_roles_and_cap(self):
        for name in ("gemma", "qwen"):
            x, v, m = fixture(name)
            errors = audit.verify(name, x, v, m)
            json.dumps(errors, allow_nan=False)
            self.assertLess(max(errors.values()), 1e-10)
            trace = v["roleTrace"]
            self.assertEqual(abs(trace[:, :, 2]).max(), 3)
            self.assertEqual(abs(trace[:, :, 3]).max(), 1.2)
            limited = abs(trace[:, :, 5] / v["sensitivity"] - trace[:, :, 6]) > 1e-6
            self.assertTrue(limited.any() and not limited.all())

    def test_each_role_column_and_consistent_but_false_signal(self):
        x, v, m = fixture("qwen")
        for role, col in np.ndindex(2, 7):
            trace = v["roleTrace"].copy()
            trace[70, role, col] += 0.0001
            with self.subTest(role=role, column=col), self.assertRaises(ValueError):
                audit.verify("qwen", x, {**v, "roleTrace": trace}, m)
        v["roleTrace"][:, :, 0] += [0.1, -0.1]
        v["signal"] += 0.1
        with self.assertRaises(ValueError):
            audit.verify("qwen", x, v, m)

    def test_derivative_shapes_keys_and_frozen_state(self):
        x, v, m = fixture("gemma")
        for key, replacement in (
            ("grad", v["grad"][:-1]),
            ("grad", np.zeros_like(v["grad"])),
            ("direction", -v["direction"]),
            ("sensitivity", np.mean(v["grad"].astype(float) @ v["direction"])),
            ("gradLogits", v["gradLogits"] * np.nan),
            ("gradTokens", v["gradTokens"][:-1]),
            ("gradLengths", v["gradLengths"].astype(float)),
            ("keys", np.zeros_like(v["keys"])),
            ("links", v["links"][:, ::-1]),
            ("lastH", -v["lastH"]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify("gemma", x, {**v, key: replacement}, m)
        for key, replacement in (
            ("ordinary", [6, 1]),
            ("restored", 1),
            ("name", "qwen"),
            ("blockIndex", 12),
            ("scale", 0.2),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify("gemma", x, v, {**m, key: replacement})

    def test_frozen_coefficients_and_training_split(self):
        x, v, m = fixture("qwen")
        for key in ("normal", "residual", "size", "proxy", "theta", "contrast"):
            changed = "qwen" + key
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify("qwen", {**x, changed: x[changed] + 0.1}, v, m)
        x["practice"] = np.concatenate((x["practice"][:-1], x["direct"][:1]))
        with self.assertRaises(ValueError):
            audit.verify("qwen", x, v, m)
