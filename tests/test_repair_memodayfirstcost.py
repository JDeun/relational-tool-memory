"""Synthetic checks for R9245–46 first-use and repeated decision costs."""

import unittest

import numpy as np
import rtm_repair_memodayfirstcost_score as s

eq = np.testing.assert_array_equal
close = np.testing.assert_allclose
NS = 1_000_000_000


class FirstCostTest(unittest.TestCase):
    def setUp(self):
        # Distinct outliers keep a mistaken mean from matching either median.
        scale = np.array([2, 3, 1, 1], dtype=np.int64)
        cpu = np.array([7, 2, 6, 9], dtype=np.int64)
        times = np.array([1, 20, 2, 3, 1], dtype=np.int64)
        reference = np.ones((32, 4, 2, 8), dtype=np.float64)
        reference[:, :, 1] = -1
        self.ref = reference
        self.correct = np.tile([14, 8, 12, 10], (32, 1)).astype(np.int64)
        self.raw = {
            "common": np.full(32, 19 * NS, np.int64),
            "commonCPU": np.full(32, 40 * NS, np.int64),
            "wall": np.tile(times[:, None] * scale * (NS // 2), (32, 1, 1)),
            "cpu": np.tile(times[::-1, None] * cpu * (NS // 2), (32, 1, 1)),
            "scores": np.repeat(reference[:, None], 5, axis=1),
        }

    def grade(self):
        return s.grade(self.raw, self.ref, self.correct)

    def test_schedule_replays_one_rng_stream(self):
        sites, order = s.m.schedule()
        rng = np.random.default_rng(924501)
        eq(sites, rng.permutation(32))
        expected = np.stack([rng.permutation(4) for _ in range(32 * 5)])
        eq(order, expected.reshape(32, 5, 4))

    def test_common_cost_and_five_run_medians(self):
        result = self.grade()
        times = np.array([[21, 22, 20, 20], [2, 3, 1, 1]])
        cpu = np.array([[47, 42, 46, 49], [7, 2, 6, 9]])
        hits = np.array([14, 8, 12, 10])
        eq(result["valid"], [True] * 4)
        eq(result["mismatch"], np.zeros(4))
        eq(result["maxError"], np.zeros(4))
        eq(result["hits"], 32 * hits)
        close(result["seconds"], 32 * times)
        close(result["cpuSeconds"], 32 * cpu)
        close(result["p95ms"], 1000 * times)
        close(result["rate"], 16 / times)
        close(result["good"], hits / times)
        relative = (hits / times)[:, :1] / (hits / times)[:, 2:] - 1
        close(result["relative"], relative)
        close(result["ci"], np.repeat(relative[..., None], 2, axis=-1))
        eq(result["wins"], [True, False])

    def test_shared_setup_paid_once_per_policy(self):
        result = self.grade()
        reads = np.array([1, 10, 100, 1000])[:, None]
        expected = reads * [14, 8, 12, 10] / (19 + reads * [2, 3, 1, 1])
        close(result["repeatGood"], expected)
        close(result["repeatGood"][0], result["good"][0])
        self.assertGreater(expected[0, 0], expected[0, 2])
        self.assertLess(expected[1, 0], expected[1, 2])

    def test_score_tolerance_and_decisions_checked_in_every_repetition(self):
        scores = self.raw["scores"]
        scores[0, 1, 0, 0, 2] += 0.9e-4
        scores[31, 4, 1, 1, 7] -= 1.1e-4
        self.ref[17, 3, 0, 6] = 1e-6
        scores[17, :, 3, 0, 6] = 1e-6
        scores[17, 3, 3, 0, 6] = -1e-6
        result = self.grade()
        close(result["maxError"], [0.9e-4, 1.1e-4, 0, 2e-6], atol=1e-14)
        eq(result["mismatch"], [0, 0, 0, 1])
        eq(result["valid"], [True, False, True, False])
        eq(result["wins"], [False, False])

    def test_one_invalid_control_vetoes_a_win(self):
        self.raw["scores"][0, 0, 1, 0, 0] += 0.01
        result = self.grade()
        eq(result["valid"], [True, False, True, True])
        self.assertTrue(np.all(result["ci"][0, :, 0] > 0))
        self.assertFalse(result["wins"][0])

    def test_paired_policy_bootstrap_and_p95(self):
        # A single policy supplies the entire advantage against the first
        # control. Resampling all 32 policies can leave that policy out.
        self.correct[:, 0] = 12
        self.correct[0, 0] = 13
        common = 3 + np.arange(32)
        cost = (1 + np.arange(32) % 5)[:, None] * [1, 2, 1, 3]
        self.raw["common"] = common * NS
        self.raw["wall"] = np.repeat(cost[:, None], 5, axis=1) * NS
        result = self.grade()
        rng = np.random.default_rng(924601)
        samples = rng.integers(32, size=(4096, 32))
        weights = np.stack([np.bincount(s, minlength=32) for s in samples])
        for i, times in enumerate((common[:, None] + cost, cost)):
            close(result["p95ms"][i], np.percentile(times, 95, axis=0) * 1000)
            good = (weights @ self.correct) / (weights @ times)
            relative = good[:, :1] / good[:, 2:] - 1
            close(result["ci"][i], np.percentile(relative, [2.5, 97.5], axis=0).T)
            self.assertGreater(result["relative"][i, 0], 0)
            self.assertEqual(result["ci"][i, 0, 0], 0)
            self.assertGreater(result["ci"][i, 1, 0], 0)
            self.assertFalse(result["wins"][i])
