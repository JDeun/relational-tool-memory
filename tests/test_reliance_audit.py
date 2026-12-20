"""Use analytic linear responses and deliberately corrupt the archived fields."""

import json
import unittest

import numpy as np
import rtm_reliance_audit as audit


def _fixture():
    rng = np.random.default_rng(2046)
    shape = (64, 4, 2)
    h = rng.uniform(-6, 6, (*shape, 3)).astype(np.float32)
    h[63] *= 0.04  # Exercise both clipped and unclipped writes.
    ab = rng.uniform(-1, 1, (*shape, 2))
    ab[:16] = [[[2, 0], [0, 2]]]
    x = {
        "mlpInput": h,
        "residual": np.zeros_like(h),
        "gate": h[..., :0],
        "logits": ab,
    }
    g = rng.normal(size=h.shape).astype(np.float32)
    g[:16] = 0
    g[:16, ..., 1] = np.arange(1, 129).reshape(16, 4, 2) / 16
    # All training derivatives lie on the second coordinate. Their median is
    # the mean of rows 64 and 65, independent of calibration and evaluation.
    k = 64.5 / 16
    related = rng.uniform(-1, 1, (64, 4, 3))
    related[:, 2] = [0, -1, 1]
    step = np.empty((64, 4, 2, 3, 2))
    y = np.empty((*step.shape, 5, 2))
    for i, report, j, order in np.ndindex(4, 2, 3, 2):
        item = j if j < i else j + 1
        cap = np.linalg.norm(h[:, item, order].astype(float), axis=1) * 0.1
        a = (2 if report == order else -2) / k
        u = np.clip(a * related[:, i, j], -cap, cap)
        step[:, i, report, j, order] = u
        effects = np.stack((u, -0.7 * u, np.clip(a, -cap, cap), -u, 0 * u), axis=1)
        out = y[:, i, report, j, order]
        out[:] = ab[:, item, order, None]
        out[..., 0] += effects * g[:, item, order, 1, None]
    v = {
        "grad": g,
        "direction": np.array([0, 1, 0], np.float32),
        "sensitivity": k,
        "scale": 2.0,
        "projected": g[..., 1].astype(float),
        "logits": y,
        "related": related.copy(),
        "step": step,
    }
    status = {
        "checkedTools": [40, 63],
        "restored": 0,
        "replayError": 0.0,
        "mainRows": 15360,
        "auditRows": 960,
        "forwardRows": 16320,
        "gradientRows": 512,
        "totalRows": 16832,
        "gradientSeconds": 0.2,
        "tailSeconds": 0.8,
        "ordinary": [6, 0],
    }
    return x, related, v, status


class RelianceAudit(unittest.TestCase):
    def test_analytic_comparison_and_training_isolation(self):
        x, r, v, m = _fixture()
        errors = audit.verify(x, r, v, m)
        json.dumps(errors, allow_nan=False)
        self.assertLess(max(errors.values()), 1e-12)
        x["gate"] = x["mlpInput"].copy()
        v["grad"][16:, ..., 0] = 150
        self.assertEqual(errors, audit.verify(x, r, v, m))
        v["grad"][0, 0, 0, 0] = 150
        with self.assertRaisesRegex(ValueError, "direction"):
            audit.verify(x, r, v, m)

    def test_paired_margin_stricter_than_individual_replay_error(self):
        x, r, v, m = _fixture()
        m["replayError"] = 0.00099
        v["logits"][..., 4, :] += [0.0004, -0.0004]
        result = audit.verify(x, r, v, m)
        self.assertAlmostEqual(result["offMarginMax"], 0.0008)
        v["logits"][..., 4, :] += [0.0002, -0.0002]
        with self.assertRaisesRegex(ValueError, "A-B"):
            audit.verify(x, r, v, m)

    def test_corruption_of_fit_step_controls_or_reports(self):
        x, r, v, m = _fixture()
        for key, index in (
            ("direction", 0),
            ("projected", (63, 3, 1)),
            ("related", (10, 0, 0)),
            ("step", (63, 1, 1, 2, 0)),
            ("logits", (40, 0, 0, 0, 1, 3, 0)),
            ("logits", (63, 2, 0, 0, 1, 1, 0)),
            ("logits", (5, 2, 0, 2, 0, 2, 0)),
            ("logits", (63, 1, 0, 1, 0, 4, 0)),
        ):
            with self.subTest(key=key, index=index), self.assertRaises(ValueError):
                damaged = v[key].copy()
                damaged[index] += 0.02
                audit.verify(x, r, {**v, key: damaged}, m)
        for key in ("scale", "sensitivity"):
            with self.assertRaises(ValueError):
                audit.verify(x, r, {**v, key: v[key] + 0.1}, m)

    def test_invalid_inputs_and_budget(self):
        x, r, v, m = _fixture()
        for bad in (r[:40], r.astype(np.float32), -1.01 * r, np.full_like(r, np.nan)):
            with self.assertRaises(ValueError):
                audit.verify(x, bad, v, m)
        for key, value in (
            ("checkedTools", [39, 63]),
            ("restored", 1),
            ("auditRows", 0),
            ("replayError", 0.0011),
            ("tailSeconds", np.inf),
            ("ordinary", [6, 1]),
            ("arms", ["joint", "off"]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.verify(x, r, v, {**m, key: value})
        with self.assertRaises(ValueError):
            audit.verify(x, r, {**v, "grad": np.zeros_like(v["grad"])}, m)
