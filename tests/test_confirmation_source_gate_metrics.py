import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_gate_metrics as metrics

PRIOR = np.array([0.25, 0.25, 0.5])
INDEX = metrics.ARMS.index


def gates(v, strength):
    n = len(strength)
    g = np.broadcast_to(strength[..., None], (n, 2, 3, 14)).copy()
    g[..., INDEX("zero") : INDEX("one") + 1] = [0, 0.5, 1]
    for i in range(n):
        previous = np.flatnonzero(
            (v["pr"] == v["pr"][i]) & (v["start"] < v["start"][i])
        )
        g[i, :, :, INDEX("lag")] = strength[previous[-1]] if len(previous) else 0.5
    return g


def sample(n=120):
    rows = np.arange(n)
    high = rows % 2 == 0
    v = {
        "ids": rows + 101,
        "start": (rows // 6) * 3600 + (rows % 6) * 10,
        "pr": rows % 3 == 0,
        "duration": rows % 7 + 1,
        "y": 1 + high.astype(int),
        "probs": np.broadcast_to([0.001, 0.499, 0.5], (n, 2, 3, 16, 3)).copy(),
    }
    p = v["probs"][:, :, :, :14].copy()
    p[..., INDEX("one"), :] = [0.001, 0.049, 0.95]
    p[..., INDEX("zero"), :] = [0.001, 0.949, 0.05]
    p[high, :, :, 0] = p[high, :, :, INDEX("one")]
    p[~high, :, :, 0] = p[~high, :, :, INDEX("zero")]
    p[..., INDEX("restored"), :] = p[..., 0, :]
    strength = np.broadcast_to(
        np.where(high, 0.5, 0.1)[:, None, None], (n, 2, 3)
    ).copy()
    return v, p, gates(v, strength)


class GateMetrics(unittest.TestCase):
    def test_paired_gains_baselines_and_selectivity(self):
        v, p, g = sample()
        original = v["probs"].copy()
        doc, raw = metrics.evaluate(v, p, g, PRIOR)
        json.dumps(doc, allow_nan=False)
        self.assertTrue(doc["passPractical"])
        self.assertTrue(doc["passUnique"])
        self.assertTrue(doc["passSelective"])
        self.assertEqual(doc["restoredError"], 0)
        self.assertEqual(raw["means"].shape, (2, 3, 16, 6))
        self.assertEqual(raw["adjustedMeans"].shape, (2, 3, 16, 6))
        self.assertEqual(raw["interval"].shape, (2, 3, 15, 2))
        np.testing.assert_allclose(raw["means"][:, :, 0, 0], 0.05**2)
        np.testing.assert_allclose(raw["difference"][..., INDEX("zero") - 1], 0.45)
        np.testing.assert_array_equal(raw["selectCounts"], 60)
        np.testing.assert_array_equal(raw["selectHours"], 20)
        np.testing.assert_allclose(raw["selectMeans"][..., 0], 0.9)
        np.testing.assert_allclose(raw["selectMeans"][..., 1], -0.9)
        np.testing.assert_allclose(raw["selectInterval"][..., 0, :], 0.9)
        np.testing.assert_allclose(raw["selectInterval"][..., 1, :], -0.9)
        np.testing.assert_array_equal(raw["selectChecks"], 0)
        np.testing.assert_array_equal(raw["baseline"][0], PRIOR)
        np.testing.assert_array_equal(
            raw["probs"][:, :, :, 15], raw["adjusted"][:, :, :, 15]
        )
        np.testing.assert_array_equal(
            raw["probs"][:, :, :, 14],
            original[:, :, :, metrics.replay.score.ARMS.index("recent")],
        )
        np.testing.assert_array_equal(v["probs"], original)
        self.assertFalse(raw["passed"][..., INDEX("restored") - 1].any())
        self.assertFalse(np.array_equal(raw["adjustedMeans"], raw["means"]))

    def test_missing_group_and_recent_time_concentration(self):
        v, p, g = sample()
        strength = g[..., 0].copy()
        strength[:, 0, 1] = 0.3
        strength[:, 1, 0] = np.where(np.arange(120) < 60, 0.7, 0.2)
        doc, raw = metrics.evaluate(v, p, gates(v, strength), PRIOR)
        self.assertFalse(doc["passSelective"])
        self.assertEqual(raw["selectCounts"][0, 1, 0], 0)
        self.assertEqual(raw["selectHours"][1, 0, 0], 10)
        self.assertFalse(raw["selectEligible"][1, 0, 0])
        self.assertFalse(raw["selective"][0, 1])
        self.assertTrue(raw["selective"][0, 2])
        self.assertTrue(np.isfinite(raw["selectInterval"]).all())
        json.dumps(doc, allow_nan=False)

    def test_sign_and_extra_control_are_separate(self):
        v, p, g = sample()
        p[..., INDEX("mainBoth"), :] = p[..., 0, :]
        g = gates(v, np.where(g[..., 0] >= 0.5, 0.1, 0.8))
        doc, raw = metrics.evaluate(v, p, g, PRIOR)
        self.assertFalse(doc["passUnique"])
        self.assertTrue(doc["passPractical"])
        self.assertFalse(doc["passSelective"])
        self.assertFalse(raw["selectPassed"].any())
        self.assertTrue(raw["selectEligible"].all())

    def test_short_flow_cannot_pass(self):
        doc, raw = metrics.evaluate(*sample(24), PRIOR)
        self.assertFalse(doc["eligible"])
        self.assertFalse(doc["passUnique"])
        self.assertFalse(raw["passed"].any())
        self.assertFalse(raw["adjustedPassed"].any())

    def test_invalid_recovery_and_lag(self):
        v, p, g = sample(24)
        v["start"][4] = v["start"][1]
        with self.assertRaises(AssertionError):
            metrics.evaluate(v, p, g, PRIOR)
        v, p, g = sample(24)
        g[0, 0, 0, INDEX("restored")] += 0.02
        with self.assertRaises(ArithmeticError):
            metrics.evaluate(v, p, g, PRIOR)
        v, p, g = sample(24)
        p[0, 0, 0, INDEX("restored")] = [0.5, 0.1, 0.4]
        with self.assertRaises(AssertionError):
            metrics.evaluate(v, p, g, PRIOR)
