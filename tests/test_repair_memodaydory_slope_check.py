"""Hand-built full-read captures for the slope arithmetic audit."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_slope_check import verify


def _example(constant=None):
    # Norms 3 and 4. The pair sums have first unit coordinate .6, -.6,
    # 0, and 1. Last pair has equal orientations so a disagreement ties.
    h = np.array(
        [
            [3, 0, 0],
            [0, 4, 0],
            [-3, 0, 0],
            [0, 4, 0],
            [0, 3, 0],
            [0, 4, 0],
            [3, 0, 0],
            [4, 0, 0],
        ],
        np.float32,
    )
    theta = np.array([1, 0, 0, 0], np.float32)
    relation = np.zeros(8, np.float32)
    if constant is None:
        relation[0] = 2
        scores = np.array([1.2, -1.2, 0, 2], np.float32)
        signed = np.array([1, -1, -1, -1, 0, 0, 0, 0], np.float32)
    else:
        relation[-1] = constant
        scores = np.full(4, constant, np.float32)
        if constant >= 0.25:
            signed = np.array([1, -1, -1, 1, 0, 0, 0, 0], np.float32)
        elif constant <= -0.25:
            signed = np.array([1, 1, -1, -1, 0, 0, 1, 1], np.float32)
        else:
            signed = np.zeros(8, np.float32)
        signed *= min(1, abs(constant))
    params = {
        "vector": np.array([0.6, 0.8, 0], np.float32),
        "direct": np.array([1, 2, 3], np.float32),
        "mean": np.array(-1.5, np.float32),
    }
    amplitude = np.float32(0.15) * signed
    values = {
        k: np.zeros((11, 8, 8), np.float32)
        for k in ("orientation", "amplitude", "tail", "final")
    }
    values.update({k: np.zeros((11, 8, 8), bool) for k in ("strong", "sent")})
    values["h42"] = np.tile(h, (11, 8, 1, 1))
    values["delta"] = np.zeros_like(values["h42"])
    values["raw"] = np.zeros((11, 8, 4), np.float32)
    values["raw"][2:8] = scores
    values["gate"] = np.clip(values["raw"], -1, 1)
    values["gate"][abs(values["raw"]) < 0.25] = 0
    values["orientation"][2:9] = [1, 0, -1, 0, 0, 0, 1, 1]
    values["amplitude"][2:8] = amplitude
    values["delta"][2] = amplitude[:, None] * params["vector"]
    values["delta"][7] = -values["delta"][2]
    values["tail"][:] = [0, 0.02, -0.01, 0.03, 0.05, -1, 1, 2]
    for j in (2, 7):
        values["tail"][j] += values["delta"][j, :, :, 0]
    values["final"][:] = values["tail"]
    values["final"][4] += amplitude * params["mean"]
    values["final"][5] += amplitude * np.array([1, 2, -1, 2, 2, 2, 1, 1], np.float32)
    values["final"][6] += np.float32(0.4) * signed
    values["bits"] = values["final"] > 0
    return values, relation, theta, params


class SlopeCheckTest(unittest.TestCase):
    def test_mixed_gates_no_confidence_filter_and_restore(self):
        raw, r, theta, params = _example()
        before = {name: data.copy() for name, data in raw.items()}
        report = verify(raw, r, theta, params)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["activeRows"], 32)
        self.assertEqual(report["gatedPairs"], 24)
        self.assertAlmostEqual(report["maxWriteOverPairMinNorm"], 0.05)
        self.assertEqual(report["changedMarginsVsBase"], [32, 0, 32, 32, 32, 32, 0])
        self.assertGreater(report["changedBitsVsBase"][0], 0)
        for field in (
            "correctedExact",
            "reappliedExact",
            "reversedExact",
            "normsExact",
        ):
            self.assertTrue(report["restoration"][field])
        for name, data in raw.items():
            self.assertEqual(data.tobytes(), before[name].tobytes())

    def test_signed_thresholds_and_inactive(self):
        for value, active in (
            (0.25, 32),
            (-0.25, 48),
            (0.24999, 0),
            (-0.24999, 0),
            (0, 0),
        ):
            with self.subTest(value=value):
                self.assertEqual(verify(*_example(value))["activeRows"], active)

    def test_corrupt_individual_arms(self):
        for key, arm in (
            ("h42", 10),
            ("raw", 2),
            ("orientation", 8),
            ("gate", 4),
            ("raw", 8),
            ("amplitude", 3),
            ("amplitude", 8),
            ("delta", 2),
            ("delta", 3),
            ("delta", 7),
            ("tail", 0),
            ("tail", 8),
            ("final", 4),
            ("final", 5),
            ("final", 6),
            ("final", 7),
            ("bits", 2),
            ("strong", 3),
            ("sent", 5),
        ):
            with self.subTest(key=key, arm=arm):
                raw, r, theta, params = _example()
                row = raw[key][arm]
                if row.dtype == bool:
                    row.flat[0] = not row.flat[0]
                else:
                    row.flat[0] += 0.1
                with self.assertRaises(ValueError):
                    verify(raw, r, theta, params)

    def test_joint_corruption_recomputed(self):
        for key in ("raw", "orientation", "amplitude", "gate", "delta"):
            with self.subTest(key=key):
                raw, r, theta, params = _example()
                if key == "delta":
                    raw[key][2] *= -1
                    raw[key][7] *= -1
                else:
                    raw[key][2 : 9 if key == "orientation" else 8] *= 0.5
                with self.assertRaises(ValueError):
                    verify(raw, r, theta, params)

    def test_signed_zero_prewrite_and_malformed(self):
        raw, r, theta, params = _example()
        raw["h42"][1, 0, 0, 1] = -0.0
        with self.assertRaises(ValueError):
            verify(raw, r, theta, params)
        raw, r, theta, params = _example()
        for key, value in (
            ("mean", np.zeros(1, np.float32)),
            ("direct", np.ones(3)),
            ("vector", np.ones(3, np.float32)),
            ("mean", np.array(np.nan, np.float32)),
        ):
            with self.assertRaises(ValueError):
                verify(raw, r, theta, {**params, key: value})
        raw["tail"][2, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            verify(raw, r, theta, params)


if __name__ == "__main__":
    unittest.main()
