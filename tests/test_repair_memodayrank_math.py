"""Synthetic rank readouts, with both orientations and an exact tie."""

import unittest

import numpy as np
from rtm_repair_memodayrank_math import audit
from test_repair_memodayscope_math import fixture as scope_fixture


def fixture():
    raw, episodes = scope_fixture()
    rng = np.random.default_rng(710)
    width = raw["h"].shape[1]
    k = rng.standard_normal((3, 2, 2, width)).astype(np.float32)
    k[1, 0, 0] = -k[0, 0, 0]
    k[2, 0, 0] = 0
    raw["learned"] = k
    raw["static"], raw["reverse"] = rng.standard_normal((2, 3, 2, 256, 8)).astype(
        np.float32
    )
    episodes["train"] = np.roll(episodes["test"], 3, axis=0)
    signs = np.where(np.arange(128) % 2, 1, -1)
    episodes["trainY"] = episodes["train"][:, (signs < 0).astype(int)].T
    raw["trainGate"] = np.empty((3, 128), dtype=np.float32)
    raw["orientation"] = np.empty(3, dtype=np.int64)
    raw["extra"] = np.empty((3, 4, 256), dtype=np.float32)

    def features(name):
        x = raw[name]
        return x / np.maximum((x * x).mean(-1, keepdims=True), 1e-12) ** 0.5

    h, f = features("h"), features("final")
    for j, (rank, direct) in enumerate(k):
        gates = np.tanh(h @ rank[0] / np.sqrt(width))
        raw["trainGate"][j] = gates[:128]
        raw["orientation"][j] = 1 if sum(gates[:128] * signs) >= 0 else -1
        raw["extra"][j, 2] = gates[128:] * raw["orientation"][j]
        combined = np.hstack((h[128:], f[128:]))
        raw["extra"][j, 1] = combined @ direct.flatten() / np.sqrt(2 * width)
        for col, name in ((0, "static"), (3, "reverse")):
            a, b = raw[name][j]
            raw["extra"][j, col] = a[:, 0] - a[:, 1] - b[:, 0] + b[:, 1]
    return raw, episodes


class TestRankMath(unittest.TestCase):
    def test_rebuilt_source_and_tie(self):
        raw, ep = fixture()
        z = audit(raw, ep)
        self.assertTrue(z["within"])
        self.assertEqual(set(z["orientation"][:2]), {-1, 1})
        self.assertEqual(z["orientation"][2], 1)
        self.assertTrue(z["orientationMatches"].all())
        self.assertEqual(z["extraError"].shape, (3, 4))
        for key in ("gate", "extra", "score", "live", "receipt"):
            self.assertLess(z[key + "Error"].max(), 2e-6)
            self.assertFalse(z[key + "Changes"].any())

    def test_independent_gate_and_direction(self):
        raw, ep = fixture()
        raw["orientation"][1] *= -1
        raw["trainGate"][2, 0] = -0.001
        raw["extra"][2, 2, 0] = -0.001
        z = audit(raw, ep)
        self.assertFalse(z["within"])
        np.testing.assert_array_equal(z["orientationMatches"], [True, False, True])
        np.testing.assert_array_equal(z["gateChanges"], [0, 0, 1])
        self.assertEqual(z["extraChanges"][2, 2], 1)
        self.assertEqual(z["extraChanges"].sum(), 1)
        raw["orientation"][1] *= -1
        self.assertTrue(audit(raw, ep)["within"])
        raw["trainGate"][2, 0] = 0.004
        self.assertFalse(audit(raw, ep)["within"])

    def test_context_and_comparison_weights(self):
        raw, ep = fixture()
        raw["static"][0, 1, 2, 1] += 0.5
        raw["reverse"][2, 1, 2, 0] -= 1.0
        raw["learned"][1, 1, 1] *= -1
        z = audit(raw, ep)
        self.assertFalse(z["within"])
        self.assertAlmostEqual(z["extraError"][0, 0], 0.5, places=5)
        self.assertAlmostEqual(z["extraError"][2, 3], 1.0, places=5)
        self.assertGreater(z["extraError"][1, 1], 0.003)
        self.assertFalse(z["scoreChanges"].any())

    def test_bad_shapes_signs_and_labels(self):
        raw, ep = fixture()
        for key, bad in (
            ("learned", raw["learned"][:, :, 0]),
            ("orientation", np.zeros(3, dtype=int)),
            ("reverse", raw["reverse"][:1]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit({**raw, key: bad}, ep)
        raw["learned"][0, 0, 1, 3] = np.inf
        with self.assertRaises(ValueError):
            audit(raw, ep)
        raw["learned"][0, 0, 1, 3] = 0.0
        ep["trainY"][0, 0] = ep["trainY"][1, 0]
        with self.assertRaises(ValueError):
            audit(raw, ep)
