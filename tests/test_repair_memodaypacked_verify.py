"""Synthetic R9013 checks of gate consistency and one-time reference costs."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaypacked_score as score
import rtm_repair_memodaypacked_verify as audit

eq = np.testing.assert_array_equal


def capture():
    gate = np.ones((2, 5, 64), dtype=bool)
    gate[1, 0, :2] = False
    gate[0, 1] = False
    setup_peak = np.full((2, 5), 1000)
    setup_peak[1, 0] = 95
    setup_mj = np.tile([2**54, 2**54 + 100000], (2, 5, 1))
    setup_mj[1, 0, 1] = 2**54 + 512
    wall = np.full(audit.SHAPE, 12.0)
    wall[1] = 5.0
    wall[2] = 9.0
    peak = np.full(audit.SHAPE, 100)
    peak[1] = 90
    energy = np.tile([2**54, 2**54 + 1000], (6, 32, 1))
    energy[1, :, 1] = 2**54 + 496
    return {
        "setupMs": np.array([[200.0, 180, 240, 211, 195], [50.0, 130, 100, 93, 105]]),
        "setupPeak": setup_peak,
        "setupTokens": np.full((2, 5), 2048),
        "setupMJ": setup_mj,
        "gate": gate,
        "wallMs": wall,
        "tokens": np.full(audit.SHAPE, 16),
        "peakExtra": peak,
        "early": np.zeros(audit.SHAPE, dtype=bool),
        "mJ": energy,
        "general": np.tile([0.0, 0.02, 2, 2], (24, 1)),
    }


class PackedVerifyTest(unittest.TestCase):
    def setUp(self):
        self.raw = [capture(), capture()]
        self.target = np.indices((4, 64, 4)).sum(0) % 2
        pred = np.tile(self.target, (2, 6, 1, 1, 1))
        # Late gets one more hit per cluster than plain. Internal gains another.
        for i in range(8):
            pred[:, [0, 2, 3, 4, 5], i % 4, i * 8, 0] ^= 1
            pred[:, [0, 4], i % 4, i * 8, 1] ^= 1
        self.lock = {"pred": pred, "ownChanges": np.array([1, 64])}

    def check(self):
        return audit.check(
            self.raw,
            self.lock,
            self.target,
            score.summarize(self.raw, self.lock, self.target),
        )

    def test_prefixes_charge_first_packed_run_once(self):
        result = self.check()
        eq(result["hits"][0, 1], [256, 512, 768, 1024])
        eq(result["hits"][1, 2], [254, 508, 762, 1016])
        eq(result["hits"][1, 4], [252, 504, 756, 1008])
        eq(result["wallMs"][0, :, 0], [3072, 1330, 2354, 3122, 3072, 3122])
        eq(result["wallMs"][0, 1], [1330, 2610, 3890, 5170])
        eq(result["peak"][0], [100, 95, 100, 100, 100, 100])
        eq(result["p95"][0], [12, 5, 9, 12, 12, 12])
        self.assertAlmostEqual(result["joulesPerCorrect"][0, 1, 0], 4.480 / 256)
        self.assertAlmostEqual(result["joulesPerCorrect"][0, 1, -1], 16.384 / 1024)
        eq(result["ci"][0, :, 0], [16, 0, 8, 8, 16, 8])
        eq(result["lateCI"], 8)
        for key in ("packed", "preserved", "latePass", "better", "efficient"):
            eq(result[key], True)

    def test_setup_gate_limit_and_median(self):
        result = self.check()
        eq(result["setupMedian"], [[200, 100]] * 2)
        eq(result["gateDiff"], [2, 2])
        self.raw[0]["gate"][1, 0, 2] = False
        self.raw[1]["setupMs"][1, 2] += 1e-6
        result = self.check()
        eq(result["packed"], False)
        eq(result["better"], True)

    def test_worlds_remain_in_same_cluster(self):
        pred = self.lock["pred"]
        # Eight errors, all in one eight-policy group across four worlds.
        pred[0, 5] = self.target
        pred[0, 5, :, :2, 0] ^= 1
        pred[1, 0, 0, 0, 1] ^= 1
        result = self.check()
        eq(result["delta"][0, 5], 8)
        eq(result["ci"][0, 5, 0], 0)
        eq(result["lateDelta"], [8, 7])
        eq(result["better"], [False, True])
        eq(result["latePass"], [True, False])

    def test_language_and_own_change_requirements(self):
        self.raw[0]["general"][0, 3] = 8
        self.lock["ownChanges"][1] = 0
        result = self.check()
        eq(result["preserved"], True)
        eq(result["better"], [True, False])
        self.raw[0]["general"][1, 3] = 8
        self.raw[1]["general"][0, 0] = 1e-15
        eq(self.check()["preserved"], False)

    def test_cost_gate_all_controls_at_full_prefix(self):
        self.raw[0]["mJ"][4, :, 1] = 2**54 + 504
        self.raw[1]["setupPeak"][1, 0] = 101
        result = self.check()
        eq(result["joulesPerCorrect"][0, 4, -1], result["joulesPerCorrect"][0, 1, -1])
        eq(result["efficient"], [True, False])
        self.raw[0]["mJ"][4, -1, 1] -= 1
        eq(self.check()["efficient"], False)
        self.raw[1]["wallMs"][3] = 4
        self.raw[0]["wallMs"][2] = 14
        result = self.check()
        eq(result["better"], [True, False])
        eq(result["latePass"], [False, True])

    def test_invalid_telemetry_and_zero_first_prefix(self):
        result = self.check()
        for key, position, invalid in (
            ("setupMJ", (0, 4, 0), -1),
            ("mJ", (1, 31, 1), 2**54),
            ("tokens", (0, 1, 3, 2), 0),
            ("setupMs", (0, 3), np.nan),
            ("setupTokens", (1, 0), 0),
        ):
            with self.subTest(key=key):
                row = capture()
                row[key][position] = invalid
                with self.assertRaises(ValueError):
                    audit.check([row, self.raw[1]], self.lock, self.target, result)
        self.lock["pred"][0, 3, 0] = 1 - self.target[0]
        with self.assertRaisesRegex(ValueError, "prefixes"):
            audit.check(self.raw, self.lock, self.target, result)

    def test_mocked_report_and_corrupt_results(self):
        rng = np.random.default_rng(382)
        self.lock["pred"][1] ^= rng.integers(2, size=audit.SHAPE)
        self.raw[0]["wallMs"] *= rng.uniform(0.4, 1.5, size=audit.SHAPE)
        result = score.summarize(self.raw, self.lock, self.target)
        rows = {
            9007: {"seeds": np.arange(4)},
            9009: self.raw[0],
            9010: self.raw[1],
            9011: self.lock,
            9012: result,
        }
        with (
            patch.object(audit.data, "read", side_effect=rows.__getitem__),
            patch.object(audit.data, "PINS", {k: str(k) for k in rows}),
            patch.object(audit.data, "labels", return_value=self.target),
        ):
            meta, out = audit.report()
        self.assertEqual(meta["run"], 9013)
        self.assertEqual(meta["sources"], list(map(str, rows)))
        eq(out["reproduced"], True)
        for k, value in result.items():
            with self.subTest(key=k):
                bad = ~value if value.dtype.kind == "b" else value + 1
                with self.assertRaisesRegex(AssertionError, k):
                    audit.check(self.raw, self.lock, self.target, result | {k: bad})
