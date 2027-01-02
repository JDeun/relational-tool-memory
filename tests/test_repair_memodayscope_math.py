"""Scope arithmetic on small-width synthetic captures, including corruptions."""

import unittest

import numpy as np
from rtm_repair_memodayscope_math import audit


def fixture():
    rng = np.random.default_rng(367)

    def rand(*shape):
        return rng.normal(0, 0.25, size=shape).astype(np.float32)

    first = np.arange(32) % 8
    clean = np.column_stack((first, (first + 1) % 8))
    wrong = np.column_stack((first, (first + 3) % 8))
    episodes = {"test": clean, "wrong": wrong, "restored": clean.copy()}
    row = np.arange(120)
    w = 6
    raw = {
        "off": rand(2, 256, 8),
        "source": rand(3, 2, 256, 8),
        "values": rand(3, 3, 256, 8, 8),
        "live": np.empty((3, 3, 120, 8), dtype=np.float32),
        "receipt": np.empty((3, 2, 256, 32, 8), dtype=np.float32),
        "scores": np.empty((3, 5, 256), dtype=np.float32),
        "params": np.tile([w, w, 16 * w + 33, w, 8 * w, 8 * w, 8 * w], (3, 1)),
        "sample": 32 * (row * 256 // 120) + row % 32,
    }
    # Force a source tie and a known maximum for the live day write.
    raw["source"][:, :, 0, :] = 0
    raw["values"][:, 0, 0, :, :] = np.eye(8, dtype=np.float32)
    for name in ("h", "final"):
        raw[name] = rand(384, w)
        raw[name][:128] += 0.2
        raw[name + "Mean"] = raw[name][:128].mean(0)
    for j in range(3):
        prefix = f"s{j}_"
        for name in ("internal", "external", "direct"):
            raw[prefix + name + "_v"] = rand(8, w)
        for name in ("steer", "linearH", "linearF"):
            raw[prefix + name + "_v"] = rand(w)
        a, b, c, d = rand(16, w), rand(16), rand(1, 16), rand(1)
        for name, val in zip(
            ("0_weight", "0_bias", "2_weight", "2_bias"), (a, b, c, d), strict=True
        ):
            raw[prefix + "mlp_gate_" + name] = val
        for i in range(256):
            scores = raw["scores"][j, :, i]
            for col, logits in enumerate((raw["source"][j], raw["off"])):
                left, right = logits[:, i, :2]
                scores[col] = (left[0] - left[1]) - (right[0] - right[1])
            for col, name, head in ((2, "h", "linearH"), (4, "final", "linearF")):
                x = raw[name][128 + i] - raw[name + "Mean"]
                x = x / np.linalg.norm(x)
                scores[col] = x.dot(raw[prefix + head + "_v"])
                if name == "h":
                    scores[3] = np.tanh(a @ (x * np.sqrt(w)) + b).dot(c[0]) + d[0]
            selected = int(scores[0] < 0)
            for k, pairs in enumerate((wrong, clean)):
                raw["receipt"][j, k, i] = raw["values"][j, 0, i, pairs[:, selected]]
        for k, ix in enumerate(raw["sample"]):
            p, o = divmod(ix, 32)
            raw["live"][j, :2, k] = raw["source"][j, :, p]
            raw["live"][j, 2, k] = raw["receipt"][j, 1, p, o]
    return raw, episodes


class TestScopeMath(unittest.TestCase):
    def test_all_paths_and_zero_selection(self):
        raw, episodes = fixture()
        z = audit(raw, episodes)
        self.assertTrue(z["within"])
        self.assertEqual(z["within"].shape, ())
        for key, shape in (("score", (3, 5)), ("live", (3, 3)), ("receipt", (3, 2))):
            self.assertEqual(z[key + "Error"].shape, shape)
            self.assertLess(z[key + "Error"].max(), 2e-6)
            np.testing.assert_array_equal(z[key + "Changes"], np.zeros(shape))
        np.testing.assert_array_equal(raw["live"][:, 2, 0].argmax(-1), np.zeros(3))

    def test_corruptions_reported_by_seed_and_path(self):
        raw, episodes = fixture()
        raw["s1_mlp_gate_2_bias"][0] += 1.0
        raw["scores"][2, 0, 0] = -0.002
        raw["receipt"][1, 0, 0, 0, 2] = 4.0
        raw["live"][0, 2, 0, 3] = 9.0
        z = audit(raw, episodes)
        self.assertFalse(z["within"])
        self.assertEqual(z["scoreChanges"][2, 0], 1)
        self.assertAlmostEqual(z["scoreError"][1, 3], 1.0, places=5)
        self.assertEqual(z["receiptError"][1, 0], 4.0)
        self.assertEqual(z["receiptChanges"][1, 0], 1)
        self.assertEqual(z["receiptChanges"].sum(), 1)
        self.assertEqual(z["liveChanges"][0, 2], 1)
        self.assertEqual(z["liveChanges"].sum(), 1)

    def test_tolerance_and_format(self):
        raw, episodes = fixture()
        raw["live"][0, 1, 0, 4] = 0.002
        z = audit(raw, episodes)
        self.assertTrue(z["within"])
        self.assertEqual(z["liveChanges"][0, 1], 1)
        for key, value in (
            ("sample", raw["sample"][::-1]),
            ("params", raw["params"] + 1),
            ("s0_steer_v", np.ones(4)),
            ("s2_internal_v", raw["s2_internal_v"] * np.nan),
            ("values", raw["values"][:1]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit({**raw, key: value}, episodes)
        with self.assertRaises(ValueError):
            audit(raw, {**episodes, "restored": episodes["wrong"]})
