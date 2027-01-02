"""Independent first- and second-view checks with shifted training means."""

import unittest

import numpy as np
from rtm_repair_memodayselect_math import check
from test_repair_memodayrank_math import fixture as rank_fixture


def fixture():
    old, ep = rank_fixture()
    rng = np.random.default_rng(8584)
    signs = np.where(ep["trainY"][:, 0] == ep["train"][0, 0], 1, -1)
    width = old["h"].shape[1]
    for k, v in old.items():
        if k in ("learned", "orientation", "hMean", "finalMean") or k.startswith(
            ("s0_", "s1_", "s2_")
        ):
            ep["test_" + k] = v
    raw = {k: old[k] for k in ("h", "final", "off")}
    raw["dualLogits"] = old["source"]
    raw["dual"] = np.stack(
        [
            old["scores"][:, 0],
            old["extra"][:, 1],
            old["scores"][:, 4],
            old["scores"][:, 2],
            old["scores"][:, 3],
            old["extra"][:, 2],
            old["scores"][:, 1],
        ],
        axis=1,
    )
    for key in ("h", "final"):
        feat = rng.normal(size=(384, width)).astype(np.float32)
        feat[:128] += 1.2
        raw["single_" + key] = feat
        raw["mean_" + key] = feat[:128].mean(0)
    raw["params"] = np.tile(
        [2 * width, 2 * width, width, width, 16 * width + 33], (3, 1)
    )
    raw["firstLogits"] = rng.standard_normal((3, 256, 8)).astype(np.float32)
    raw["firstLogits"][:, 0] = 0
    raw["trainGate"] = np.zeros((3, 128), dtype=np.float32)
    raw["orientation"] = np.ones(3, dtype=np.int64)
    raw["single"] = np.zeros_like(raw["dual"])

    def scaled(key):
        x = raw["single_" + key] - raw["mean_" + key]
        return x / np.sqrt(np.maximum((x * x).mean(-1, keepdims=True), 1e-12))

    h, f = scaled("h"), scaled("final")
    for j in range(3):
        p = f"s{j}_"
        for k, v in old.items():
            if k.startswith((p + "linear", p + "mlp")):
                raw[k] = -v
        rank, matched = old["learned"][j]
        raw[p + "internal_v"] = rank.copy()
        raw[p + "matched_v"] = matched.copy()
        gate = np.tanh(h @ rank[0] / np.sqrt(width))
        raw["trainGate"][j] = gate[:128]
        raw["orientation"][j] = 1 if np.dot(gate[:128], signs) >= 0 else -1
        output = raw["single"][j]
        output[0] = raw["firstLogits"][j, :, :2] @ np.array([1.0, -1.0])
        output[1] = np.hstack([h[128:], f[128:]]) @ matched.ravel() / np.sqrt(2 * width)
        output[2] = (f[128:] @ raw[p + "linearF_v"]) / np.sqrt(width)
        output[3] = (h[128:] @ raw[p + "linearH_v"]) / np.sqrt(width)
        a, b, c, d = [
            raw[p + "mlp_gate_" + k]
            for k in ("0_weight", "0_bias", "2_weight", "2_bias")
        ]
        output[4] = (c @ np.tanh(a @ h[128:].T + b[:, None]) + d).ravel()
        output[5] = gate[128:] * raw["orientation"][j]
        output[6] = raw["off"][0, :, :2] @ np.array([1.0, -1.0])
    return raw, ep, "test", signs


class CheckDaySelect(unittest.TestCase):
    def test_reconstruct_with_different_centers(self):
        out = check(*fixture())
        self.assertTrue(out["within"])
        self.assertTrue(out["orientationMatches"].all())
        np.testing.assert_array_equal(out["orientation"][:, 2], [1, 1])
        for key, shape in (("single", (3, 7)), ("dual", (3, 7)), ("gate", (3,))):
            self.assertEqual(out[key + "Error"].shape, shape)
            self.assertLess(out[key + "Error"].max(), 2e-6)
            self.assertFalse(out[key + "Changes"].any())

    def test_subthreshold_decision_changes_and_orientations(self):
        raw, ep, name, s = fixture()
        raw["single"][1, 0, 0] = -0.0001
        raw["dual"][2, 5, 0] = -0.0001
        raw["trainGate"][2, 0] = -0.0001
        out = check(raw, ep, name, s)
        self.assertFalse(out["within"])
        for key in ("single", "dual", "gate"):
            self.assertEqual(out[key + "Changes"].sum(), 1)
        raw, ep, name, s = fixture()
        raw["orientation"][1] *= -1
        ep["test_orientation"][0] *= -1
        out = check(raw, ep, name, s)
        self.assertFalse(out["within"])
        np.testing.assert_array_equal(out["orientationMatches"], [[1, 0, 1], [0, 1, 1]])

    def test_changes_to_means_features_and_weights(self):
        raw, ep, name, s = fixture()
        raw["mean_final"][2] -= 1.0
        ep["test_hMean"][1] += 2.0
        raw["s1_mlp_gate_2_bias"] += 1.0
        ep["test_s2_linearF_v"] *= -1
        raw["single_h"][131] *= -1
        raw["firstLogits"][2, 2, 1] += 1.0
        out = check(raw, ep, name, s)
        self.assertFalse(out["within"])
        np.testing.assert_allclose(out["meanError"], [[0, 1], [2, 0]], atol=1e-6)
        for k, i, j in (
            ("single", 1, 4),
            ("dual", 2, 2),
            ("single", 0, 3),
            ("single", 2, 0),
        ):
            self.assertGreater(out[k + "Error"][i, j], 0.003)

    def test_malformed_labels_or_trace(self):
        raw, ep, name, s = fixture()
        for bad in (s.astype(float), -s, s[:127]):
            with self.assertRaises(ValueError):
                check(raw, ep, name, bad)
        for k, v in (
            ("single_h", raw["single_h"][:-1]),
            ("params", raw["params"] + 1),
            ("s1_internal_v", np.zeros((2, 9))),
            ("s0_linearF_v", raw["s0_linearF_v"] * np.nan),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                check({**raw, k: v}, ep, name, s)
