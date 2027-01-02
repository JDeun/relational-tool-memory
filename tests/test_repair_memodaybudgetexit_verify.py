"""Synthetic resource traces for the R8947 audit. No experiment reads."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaybudgetexit_score as scoring
import rtm_repair_memodaybudgetexit_verify as verify

eq = np.testing.assert_array_equal


def sample():
    wall = np.broadcast_to(
        np.array([21.0, 21.0, 20.0, 20.0, 30.0])[:, None, None], verify.SHAPE
    ).copy()
    peak = np.full(verify.SHAPE, 100)
    peak[2:4, 0, 0] = 101
    early = np.zeros(verify.SHAPE, dtype=np.int64)
    early[2:4, ::2, 2] = 1
    tokens = np.full(verify.SHAPE, 32)
    tokens[4] *= 2
    states = np.zeros(verify.SHAPE, dtype=np.int64)
    states[[1, 3, 4]] = 1024
    energy = np.tile([100, 1100], (5, 8, 1))
    energy[2:4, :, 1] -= 50
    energy[4, :, 1] += 500
    return {
        "wallMs": wall,
        "peakExtra": peak,
        "early": early,
        "tokens": tokens,
        "stateBytes": states,
        "mJ": energy,
    }


class BudgetExitVerifyTest(unittest.TestCase):
    def setUp(self):
        self.raw = [sample(), sample()]
        self.truth = {"target": np.indices((64, 4)).sum(0) % 2}
        self.lock = {"pred": np.tile(self.truth["target"], (2, 5, 1, 1))}

    def check(self):
        score = scoring.summarize(self.raw, self.lock, self.truth)
        return verify.verify(self.raw, self.lock, self.truth, score)

    def test_thresholds_and_comparison_order(self):
        result = self.check()
        eq(result["hits"], 256)
        eq(result["passed"], [[True, True, True, False, True]] * 2)
        eq(result["tokens"][0], [8192, 8192, 8192, 8192, 16384])
        eq(result["exits"][1], [0, 0, 32, 32, 0])
        eq(result["p95"][1], [21, 21, 20, 20, 30])
        eq(result["peak"][1], [100, 100, 101, 101, 100])
        eq(result["goodputRatio"][0, [1, 2, 4]], 1.05)
        eq(result["energyRatio"][0, [1, 2, 4]], 0.95)
        self.raw[0]["wallMs"][3, 0, 0] += 1e-6
        self.raw[1]["mJ"][2, 7, 1] += 1
        eq(self.check()["passed"][0], [True, False, False, False, True])
        eq(self.check()["passed"][1], [True, True, True, False, False])

    def test_hit_loss_tolerance_and_peak_limit(self):
        self.lock["pred"][0, :2, 0, :2] ^= 1
        self.lock["pred"][1, :2, 0, :3] ^= 1
        result = self.check()
        eq(result["deltaHits"][:, 0], [-2, -3])
        eq(result["passed"][:, 0], [True, False])
        self.raw[0]["peakExtra"][1, 2, 0] = 102
        self.assertFalse(self.check()["passed"][0, 0])

    def test_linear_p95_and_unrounded_gate(self):
        for row in self.raw:
            row["wallMs"][4] = 100.0
            path = row["wallMs"][1].ravel()
            path[242:] = 102.0
            path[243:] = 106.0
        self.raw[1]["wallMs"][1].flat[243:] += 1e-6
        result = self.check()
        self.assertEqual(result["p95"][0, 1], 103)
        self.assertGreater(result["p95"][1, 1], 103)
        eq(result["passed"][:, 0], [True, False])

    def test_invalid_measurements_or_zero_hits_fail_closed(self):
        score = self.check()
        for key, idx, value in (
            ("early", (3, 5, 3), 2),
            ("wallMs", (1, 3, 1), np.nan),
            ("tokens", (2, 3, 2), 0),
            ("stateBytes", (2, 2, 2), -1),
            ("peakExtra", (3, 3, 3), -1),
            ("mJ", (0, 0), [-1, 1]),
            ("mJ", (0, 3), [100, 100]),
            ("mJ", (1, 0), [100, 90]),
        ):
            with self.subTest(key=key, index=idx):
                bad = sample()
                bad[key][idx] = value
                with self.assertRaises(ValueError):
                    verify.verify([self.raw[0], bad], self.lock, self.truth, score)
        self.lock["pred"][0, 2] ^= 1
        with self.assertRaisesRegex(ValueError, "Zero hits"):
            verify.verify(self.raw, self.lock, self.truth, score)

    def test_report_and_corrupt_scores(self):
        rng = np.random.default_rng(773)
        self.raw[0]["wallMs"] *= rng.uniform(0.2, 1.5, verify.SHAPE)
        self.lock["pred"][1] ^= rng.integers(2, size=verify.SHAPE)
        scores = scoring.summarize(self.raw, self.lock, self.truth)
        source = {8943: self.raw[0], 8944: self.raw[1], 8945: self.lock, 8946: scores}
        with (
            patch.object(verify.data, "PINS", {k: str(k) for k in source}),
            patch.object(verify.data, "read", side_effect=source.__getitem__),
            patch.object(verify.data, "labels", return_value=self.truth),
        ):
            meta, checked = verify.report()
        self.assertEqual(meta["run"], 8947)
        eq(checked["reproduced"], [True, True])
        eq(checked["passed"], scores["passed"])
        for key, value in scores.items():
            with self.subTest(key=key):
                changed = ~value if key == "passed" else value + 1
                with self.assertRaisesRegex(AssertionError, key):
                    verify.verify(
                        self.raw, self.lock, self.truth, scores | {key: changed}
                    )
