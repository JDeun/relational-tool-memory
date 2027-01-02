"""Synthetic checks for R9248–49 source-score reuse and correction costs."""

import unittest

import numpy as np
import rtm_repair_memodaypaircache_score as s

eq = np.testing.assert_array_equal
close = np.testing.assert_allclose
MS = 1_000_000


class PairCacheTest(unittest.TestCase):
    def setUp(self):
        # Opposite tenants, with half the slots reversed only at stage 2.
        direction = np.ones((4, 2, 64), dtype=np.int8)
        direction[:, 1] = -1
        direction[2, :, :32] *= -1
        self.direction = direction
        self.ref = np.broadcast_to(direction[None, ..., None], (4, 4, 2, 64, 4)).astype(
            float
        )
        self.ref[1] = 1
        self.ref[2, :, :, 48:] *= -1
        self.ref[3, :, :, 40:] *= -1
        truth = direction[0, :, :, None]
        self.hits = (self.ref == truth).sum((2, 3, 4))
        self.raw = {
            "wall": np.tile(np.array([[10], [9]], np.int64) * MS, (24, 4, 1, 4)),
            "cpu": np.full((24, 4, 2, 4), 17 * MS, np.int64),
            "scores": np.repeat(self.ref[:, None], 2, axis=1)[None].repeat(24, axis=0),
            "relation": np.tile(direction, (24, 4, 2, 1, 1, 1)),
            "bytes": np.tile([0, 4096], (4, 1)),
            "shared": np.asarray(3 * 1024**2),
            "evidence": np.asarray(6656),
        }

    def grade(self):
        return s.grade(self.raw, self.ref, self.direction, self.hits)

    def test_exact_ten_percent_and_correct_decisions_per_second(self):
        result = self.grade()
        eq(result["maxError"], 0)
        eq(result["mismatch"], 0)
        eq(result["valid"], np.ones((4, 2), bool))
        eq(result["hits"], self.hits)
        ms = self.raw["wall"][0] / MS
        close(result["wallMs"], ms)
        close(result["cpuMs"], 17)
        close(result["p95Ms"], ms)
        total = np.tile([40, 36], (4, 1))
        close(result["totalMs"], total)
        correct = np.array([1792, 1024, 1280, 1024])
        close(result["good"], 1000 * correct[:, None] / total)
        close(result["saving"], 0.1)
        close(result["ci"], 0.1)
        eq(result["faster"], np.ones((4, 2), bool))
        close(result["relative"], [0.4, 0.75])
        close(result["relCI"], [[0.4, 0.4], [0.75, 0.75]])
        self.assertTrue(result["wins"])

    def test_cold_cost_reverses_whole_cycle_and_one_ns_breaks_threshold(self):
        self.raw["wall"][:, 0, 1, 0] = 50 * MS
        self.raw["wall"][0, 1, 1, 3] += 1
        result = self.grade()
        close(result["saving"][0], [0.1, 1 - 77 / 40])
        eq(
            result["faster"],
            [[True, False], [False, False], [True, True], [True, True]],
        )
        self.assertTrue((result["relative"] < 0).all())
        self.assertFalse(result["wins"])

    def test_paired_sums_and_uncertain_gains(self):
        # Half the repeats have fast correction. Resample whole cycles together.
        wall = self.raw["wall"]
        wall[:12, 0, :, 3] = np.array([5, 1]) * MS
        wall[12:, 0, :, 3] = np.array([15, 17]) * MS
        wall[:, 2, 1, :] = 7 * MS
        wall[:12, 2, 1, 0] = 3 * MS
        result = self.grade()
        close(result["wallMs"][0, 1, 3], 9)
        close(result["p95Ms"][0, 1, 3], 17)
        close(result["saving"][0], [0.1, 0.1])
        draws = np.random.default_rng(924901).integers(24, size=(4096, 24))
        fast = (draws < 12).sum(1)
        slow = 24 - fast
        correction = fast + 17 * slow
        cycle = 24 * 27 + correction
        saved = 1 - correction / (5 * fast + 15 * slow)
        gain = 1.4 * (24 * fast + 28 * slow) / cycle - 1
        close(result["ci"][0, 0], np.quantile(saved, [0.025, 0.975]))
        close(result["relCI"][0], np.quantile(gain, [0.025, 0.975]))
        self.assertLess(result["ci"][0, 0, 0], 0)
        self.assertFalse(result["faster"][0, 0])
        self.assertGreater(result["relative"][0], 0)
        self.assertLess(result["relCI"][0, 0], 0)
        self.assertFalse(result["wins"])

    def test_stale_scores_and_incorrect_route_are_independently_detected(self):
        self.raw["scores"][5, 0, 1, 3] = self.ref[0, 2]
        self.raw["relation"][8, 1, 0, 2, 1, 0] *= -1
        result = self.grade()
        eq(result["mismatch"][0], [0, 256])
        eq(result["maxError"][0], [0, 2])
        eq(result["mismatch"][1], 0)
        eq(result["valid"], [[True, False], [False, True], [True, True], [True, True]])
        eq(result["faster"][:2], False)
        eq(result["faster"][2:], True)
        self.assertFalse(result["wins"])

    def test_same_sign_restoration_and_small_error_sign_flip(self):
        self.raw["scores"][0, 1, 1, 3, 0, 0, 0] += 1e-6
        self.ref[2, 1, 0, 0, 0] = 1e-6
        self.raw["scores"][:, 2, :, 1, 0, 0, 0] = 1e-6
        self.raw["scores"][3, 2, 0, 1, 0, 0, 0] = -1e-6
        self.raw["scores"][4, 3, 1, 1, 0, 0, 0] += 0.001
        result = self.grade()
        self.assertTrue((result["maxError"][:3] < 1e-4).all())
        eq(result["mismatch"][1:], [[0, 0], [1, 0], [0, 0]])
        eq(result["valid"], [[True, True], [True, False], [False, True], [True, False]])
        self.assertFalse(result["wins"])

    def test_storage_budget_and_evidence_mismatch(self):
        self.raw["bytes"][3, 1] += 1
        result = self.grade()
        eq(result["valid"][:3], True)
        eq(result["valid"][3], [True, False])
        eq(result["faster"][3], False)
        self.assertFalse(result["wins"])
        self.raw["bytes"][3, 1] -= 1
        for key in ("shared", "evidence"):
            with self.subTest(key=key):
                self.raw[key] -= 1
                result = self.grade()
                eq(result["valid"], False)
                eq(result["faster"], False)
                self.assertFalse(result["wins"])
                self.raw[key] += 1
