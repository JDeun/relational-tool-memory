"""Synthetic verification of whole-batch time and device energy thresholds."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaypayoff_score as scoring
import rtm_repair_memodaypayoff_verify as verify

eq = np.testing.assert_array_equal


def measurements():
    wall = np.ones((7, 64, 4))
    wall[0] *= 2
    energy = np.tile([100, 1100], (7, 8, 1))
    energy[0, :, 1] = 2100
    peak = np.full(wall.shape, 100)
    peak[1, 63, 3] = 600
    return {
        "wallMs": wall,
        "trainingMs": np.array(768.0),
        "mJ": energy,
        "trainingMJ": np.array([100, 16100]),
        "peakExtra": peak,
        "trainingPeak": np.array(500),
    }


class TestPayoffVerifier(unittest.TestCase):
    def setUp(self):
        self.raw = measurements()
        self.hits = np.full(7, 128)

    def audit(self):
        return verify.audit(self.raw, self.hits)

    def test_strict_payback_and_stage_peaks(self):
        obs = self.audit()
        eq(obs["crossing"], [[4, 3]] * 6)
        eq(obs["joint"], 4)
        eq(obs["peak"], [100, 600, 500, 500, 500, 500, 500])
        eq(obs["goodput"][0], [250, 250])
        eq(obs["goodput"][1], [128000 / 1024, 512000 / 1792])
        eq(obs["perHit"][0], [16 / 128, 16 / 128])
        eq(obs["perHit"][3], [24 / 128, 48 / 512])
        self.assertTrue(obs["passed"])

    def test_one_ns_and_integer_boundaries(self):
        self.raw["trainingMs"] = np.array(1024.0)
        self.assertFalse(self.audit()["passed"])
        self.raw["wallMs"][3, 0, 1] -= 0.000001
        self.assertTrue(self.audit()["passed"])
        self.assertEqual(verify.crossing(128, 128, 2, 1, 10**19), 10**19 + 1)
        self.assertEqual(verify.crossing(100, 50, 2, 1, 100), -1)

    def test_fewer_hits_reject_even_with_low_costs(self):
        self.hits[3] = 127
        obs = self.audit()
        self.assertEqual(obs["joint"][2], 4)
        self.assertFalse(obs["passed"])

    def test_missing_precedes_unreachable(self):
        self.raw["wallMs"][1:3] *= 2
        self.raw["mJ"][1, 3] = [-1, 10]
        obs = self.audit()
        eq(obs["crossing"][:2], [[-1, 0], [-1, 3]])
        eq(obs["joint"][:2], [0, -1])
        eq(obs["perHit"][1], -1)
        self.raw["mJ"][0, 0] = [10, 10]
        obs = self.audit()
        eq(obs["joint"], 0)
        eq(obs["perHit"][0], -1)
        eq(obs["perHit"][2], [24 / 128, 48 / 512])

    def test_invalid_fit_only_affects_trained_methods(self):
        self.raw["trainingMJ"] = np.array([3, 2])
        obs = self.audit()
        eq(obs["joint"], 0)
        eq(obs["perHit"][1:], -1)
        eq(obs["perHit"][0], 16 / 128)
        self.assertFalse(obs["passed"])

    def test_zero_denominators(self):
        self.hits[3] = 0
        obs = self.audit()
        eq(obs["crossing"][2], 0)
        eq(obs["goodput"][3], 0)
        eq(obs["perHit"][3], -1)
        self.hits[0] = 0
        eq(self.audit()["crossing"], 0)

    def test_replay_and_detect_tampering(self):
        rng = np.random.default_rng(13)
        second = measurements()
        second["wallMs"] = rng.integers(1, 10000000, (7, 64, 4)) / 1e6
        second["mJ"][3, 2, 1] = 0
        hits = np.stack([self.hits, rng.integers(0, 257, 7)])
        source = {8915: self.raw, 8916: second, 8918: {"hits": hits}}
        with (
            patch.object(verify.data, "PINS", {n: str(n) for n in (*source, 8923)}),
            patch.object(verify.data, "read", side_effect=source.__getitem__),
            patch.object(verify.thin, "read", side_effect=source.__getitem__),
        ):
            _, score = scoring.report()
            source[8923] = score
            meta, result = verify.report()
            self.assertEqual(meta["run"], 8924)
            eq(result["reproduced"], True)
            for key, value in score.items():
                with self.subTest(key=key):
                    score[key] = value + 1 if key != "passed" else ~value
                    with self.assertRaisesRegex(AssertionError, key):
                        verify.report()
                    score[key] = value
