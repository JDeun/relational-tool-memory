"""R8961 synthetic checks of paired confidence intervals and preparation costs."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaypairedhint_score as score
import rtm_repair_memodaypairedhint_verify as audit

eq = np.testing.assert_array_equal


def capture():
    duration = np.full((7, 64, 4), 10.0)
    duration[3] = 5
    peak = np.full(duration.shape, 100)
    peak[3] = 90
    counters = np.tile([2**54, 2**54 + 1000], (7, 8, 1))
    counters[3, :, 1] -= 500
    return {
        "wallMs": duration,
        "peakExtra": peak,
        "mJ": counters,
        "setupMs": np.full(64, 2.0),
        "setupMJ": np.array([200, 1400]),
        "setupPeak": np.array(95),
        "gate": np.arange(64) % 2,
    }


class PairedHintAuditTest(unittest.TestCase):
    def setUp(self):
        self.raw = [capture(), capture()]
        self.raw[1]["gate"][:4] = 0
        self.truth = {"target": np.indices((64, 4)).sum(0) % 2}
        pred = np.tile(self.truth["target"], (2, 7, 1, 1))
        pred[:, [0, 1, 2, 4, 5], ::2, 0] ^= 1
        self.lock = {"pred": pred}

    def check(self):
        result = score.summarize(self.raw, self.lock, self.truth)
        return audit.verify(self.raw, self.lock, self.truth, result)

    def test_costs_only_apply_to_arms_using_hints(self):
        result = self.check()
        eq(result["passed"], [True, True])
        eq(result["efficient"], [True, True])
        eq(result["gateCount"], [32, 30])
        eq(result["hits"][0], [224, 224, 224, 256, 224, 224, 256])
        eq(result["ciHits"][0, :, 0], [32, 32, 32, 0, 32, 32, 0])
        eq(result["ciHits"][0, :, 1], result["deltaHits"][0])
        eq(result["peak"][0, 3], 90)
        eq(result["coldPeak"][0, 3], 95)
        eq(result["coldPeak"][0, 1], 100)
        self.assertAlmostEqual(result["goodput"][0, 3], 200.0)
        self.assertAlmostEqual(result["coldGoodput"][0, 3], 256 / 1.408)
        self.assertAlmostEqual(result["coldJoulesPerCorrect"][0, 3], 5.2 / 256)
        self.assertAlmostEqual(result["coldJoulesPerCorrect"][0, 2], 9.2 / 224)
        for key, cold in (
            ("goodput", "coldGoodput"),
            ("joulesPerCorrect", "coldJoulesPerCorrect"),
            ("peak", "coldPeak"),
        ):
            eq(result[key][:, [0, 6]], result[cold][:, [0, 6]])

    def test_six_hits_in_one_question_or_six(self):
        pred = self.lock["pred"]
        pred[:, 5] = self.truth["target"]
        pred[0, 5, :12:2, 1] ^= 1
        pred[1, 5, :2, :3] ^= 1
        result = self.check()
        eq(result["deltaHits"][:, 5], [6, 6])
        self.assertGreater(result["ciHits"][0, 5, 0], 0)
        self.assertEqual(result["ciHits"][1, 5, 0], 0)
        eq(result["passed"], [True, False])
        eq(result["efficient"], [True, False])
        pred[0, 5, 0, 1] ^= 1
        self.assertFalse(self.check()["passed"][0])

    def test_efficiency_is_strict_only_for_goodput(self):
        # Cold time is 1408 ms. Early control matches that, excluding setup.
        self.raw[0]["wallMs"][6] = 5.5
        self.raw[1]["peakExtra"][6] = 95
        self.raw[1]["mJ"][6, :, 1] = 2**54 + 650
        result = self.check()
        eq(result["passed"], [True, True])
        eq(result["efficient"], [False, True])
        self.raw[1]["mJ"][6, 0, 1] -= 1
        self.assertFalse(self.check()["efficient"][1])

    def test_setup_peak_and_interpolated_tail(self):
        self.raw[0]["setupPeak"] = np.array(101)
        latency = self.raw[1]["wallMs"][3].reshape(-1)
        latency[242:] = 9
        latency[243:] = 13
        result = self.check()
        eq(result["p95"][:, 3], [5.0, 10.0])
        eq(result["efficient"], [False, True])
        latency[242] += 1e-6
        self.assertFalse(self.check()["efficient"][1])

    def test_invalid_counters_and_no_hits(self):
        result = self.check()
        for key, index, invalid in (
            ("setupMJ", 0, -1),
            ("setupMJ", 1, 200),
            ("mJ", (0, 0, 1), 2**54),
            ("mJ", (5, 2, 0), -1),
            ("gate", 2, 2),
            ("setupPeak", (), -1),
            ("setupMs", 0, np.nan),
        ):
            with self.subTest(key=key, index=index):
                row = capture()
                row[key][index] = invalid
                with self.assertRaises(ValueError):
                    audit.verify([row, self.raw[1]], self.lock, self.truth, result)
        self.lock["pred"][0, 6] ^= 1
        with self.assertRaisesRegex(ValueError, "zero hits"):
            audit.verify(self.raw, self.lock, self.truth, result)

    def test_corrupt_results_and_report(self):
        rng = np.random.default_rng(13)
        self.lock["pred"][1] ^= rng.integers(2, size=(7, 64, 4))
        self.raw[0]["wallMs"] *= rng.uniform(0.2, 2.0, (7, 64, 4))
        result = score.summarize(self.raw, self.lock, self.truth)
        obs = {8957: self.raw[0], 8958: self.raw[1], 8959: self.lock, 8960: result}
        with (
            patch.object(audit.data, "read", side_effect=obs.__getitem__),
            patch.object(audit.data, "labels", return_value=self.truth),
            patch.object(audit.data, "PINS", {k: str(k) for k in obs}),
        ):
            metadata, verified = audit.report()
        self.assertEqual(metadata["run"], 8961)
        eq(verified["reproduced"], [True, True])
        for key in ("passed", "efficient"):
            eq(verified[key], result[key])
        for key, value in result.items():
            with self.subTest(key=key):
                bad = ~value if value.dtype.kind == "b" else value + 1
                with self.assertRaisesRegex(AssertionError, key):
                    audit.verify(self.raw, self.lock, self.truth, result | {key: bad})
