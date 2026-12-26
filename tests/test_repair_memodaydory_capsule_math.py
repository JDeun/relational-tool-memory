"""Synthetic dual fits and failure cases for the capsule arithmetic audit."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_capsule_fit import fit, propose
from rtm_repair_memodaydory_capsule_math import audit


def _features(h, w, r, base):
    rows = []
    delta = []
    for x, score in zip(h, base, strict=True):
        p = propose(x, w, r)
        d = p["delta"].astype(x.dtype)
        delta.append(d)
        y = x.astype(float)
        scale = np.max(abs(y), axis=1, keepdims=True)
        y /= np.where(scale > 0, scale, 1.0)
        norm = np.linalg.norm(y, axis=1, keepdims=True)
        y /= np.where(norm > 0, norm, 1.0)
        rows.append(
            np.column_stack(
                (y, d, p["level"], np.repeat(p["relation"], 2), p["message"], score)
            )
        )
    return np.vstack(rows), np.stack(delta)


def _example(dtype):
    index = np.arange(512).reshape(8, 8, 8)
    z = np.arange(64).reshape(8, 8)
    h = np.sin(index**2 * 0.07).astype(dtype)
    base = np.sin(z * 0.31).astype(dtype)
    full = np.cos(z**2 * 0.11).astype(dtype)
    w, r = fit(h, full > 0)
    x, _ = _features(h, w, r, base)
    residual = (full.astype(float) - base.astype(float)).ravel()
    coef = x.T @ np.linalg.solve(np.eye(64) + x @ x.T, residual)
    other = np.cos(index**2 * 0.04).astype(dtype)
    other[1, 3] = 0
    other[2, :2] *= np.finfo(dtype).tiny
    baseline = np.cos(z * 0.19).astype(dtype)
    xt, delta = _features(other, w, r, baseline)
    direct = baseline + (xt @ coef).reshape(8, 8)
    return (
        {"h": h, "base": base, "full": full, "w": w, "r": r, "coef": coef},
        {"h": other, "base": baseline, "delta": delta, "direct": direct},
    )


class CapsuleMathTest(unittest.TestCase):
    def test_independent_dual_fit_and_rounded_delta(self):
        for dtype in (np.float32, np.float64):
            train, test = _example(dtype)
            report = audit(train, test)
            self.assertTrue(report["passed"], report)
            self.assertGreater(report["train"]["effectiveMoves"], 0)
            self.assertLess(report["test"]["nonzeroProposals"], 64)
            self.assertEqual(report["test"]["capFailures"], 0)
            json.dumps(report, allow_nan=False)

    def test_zero_fit_and_ignored_test_targets(self):
        z = np.zeros((8, 8))
        h = np.zeros((8, 8, 8))
        tr = {
            "h": h,
            "base": z,
            "full": z,
            "w": np.zeros(8),
            "r": np.zeros(16),
            "coef": np.zeros(20),
        }
        te = {"h": h, "base": z, "direct": z, "delta": h}
        actual = audit(tr, te)
        self.assertTrue(actual["passed"])
        self.assertEqual(actual["test"]["effectiveMoves"], 0)
        self.assertEqual(actual, audit(tr, {**te, "full": object()}))
        te["delta"] = h.copy()
        te["delta"][0, 0, 0] = 1e-15
        report = audit(tr, te)
        self.assertFalse(report["passed"])
        self.assertEqual(report["test"]["capFailures"], 1)

    def test_detect_weight_delta_score_and_feature_order_changes(self):
        for key in ("w", "r", "coef", "delta", "direct"):
            tr, te = _example(np.float32)
            value = tr[key] if key in tr else te[key]
            value.flat[0] += 0.01
            self.assertFalse(audit(tr, te)["passed"], key)
        tr, te = _example(np.float64)
        tr["coef"][[17, 18]] = tr["coef"][[18, 17]]
        self.assertGreater(audit(tr, te)["errors"]["directWeight"], 1e-9)

    def test_malformed_inputs(self):
        tr, te = _example(np.float64)
        for changes in (
            {"base": te["base"][:7]},
            {"h": te["h"].astype(np.float32)},
            {"direct": te["direct"] * np.nan},
            {"delta": np.zeros((8, 8))},
        ):
            with self.assertRaises(ValueError):
                audit(tr, {**te, **changes})
        with self.assertRaises(ValueError):
            audit({**tr, "coef": tr["coef"].astype(np.float32)}, te)
