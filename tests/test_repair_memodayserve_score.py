"""Serving gates on synthetic arrivals. No model outputs or records required."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayserve_score as score

eq = np.testing.assert_array_equal


class ServeScoreTest(unittest.TestCase):
    def setUp(self):
        self.future = np.tile([0, 1], (64, 4, 1))
        self.target = np.zeros((64, 4), dtype=np.int64)
        self.choice = np.arange(64) % 2
        shape = (2, 6, 64)
        pred = np.zeros((*shape, 4), dtype=np.int64)
        pred[:, 0] = self.choice[:, None]
        pred[:, 5] = 1
        times = np.empty((*shape, 4))
        times[0] = [10, 20, 30, 40]
        times[1] = 30
        self.raw = {
            "pred": pred,
            "completedMs": times,
            "wallMs": times[..., -1].copy(),
            "cpuMs": np.full(shape, 2.0),
            "peakExtra": np.full(shape, 800),
            "cacheBytes": np.full(shape, 480),
            "tokens": np.full(shape, 32),
            "forwards": np.broadcast_to(np.array([5, 2])[:, None, None], shape).copy(),
            "mJ": np.tile([100, 1100], (2, 6, 8, 1)),
        }
        for k in ("peakExtra", "cacheBytes", "tokens", "forwards"):
            self.raw[k][:, 0] = 0
        self.raw["mJ"][:, 0] = -1

    def summarize(self):
        return score.summarize(
            self.raw, self.raw["pred"].copy(), self.future, self.choice, self.target
        )

    def test_rates_resources_and_first_response(self):
        result = self.summarize()
        eq(result["hits"][:, 4], 256)
        eq(result["bySource"][0, 0], [1, 0])
        eq(result["bySource"][0, 4], [1, 1])
        eq(result["instructed"][:, 4], 128)
        eq(result["chosenAccuracy"][:, 4], 0.5)
        eq(result["wallQuantile"][:, 4], [[40, 40], [30, 30]])
        eq(result["firstMs"][:, 4], [[10, 10], [30, 30]])
        eq(result["nextMs"][4], [10, 10])
        eq(result["wallMs"][:, 4], [2560, 1920])
        eq(result["cpuMs"][:, 4], 128)
        eq(result["cpuPerOrderMs"][:, 4], 0.5)
        eq(result["forwards"][:, 4], [320, 128])
        eq(result["tokens"][:, 4], 2048)
        eq(result["cachePeak"][:, 4], 480)
        eq(result["peak"][:, 4], 800)
        self.assertEqual(result["throughput"][0, 0], 100)
        self.assertEqual(result["goodput"][0, 0], 50)
        self.assertEqual(result["goodput"][0, 4], 100)
        eq(result["interval"], 0.75)
        self.assertTrue(result["faster"])
        self.assertTrue(result["lean"])
        eq(result["directWin"], False)
        eq(result["explicitWin"], True)

    def test_two_differences_allowed_and_one_peak_can_block_lean(self):
        self.raw["pred"][1, 4, 0, :2] = 1
        self.raw["peakExtra"][1, 4, 63] += 1
        result = self.summarize()
        self.assertEqual(result["match"][4], 254)
        self.assertTrue(result["faster"])
        self.assertFalse(result["lean"])
        eq(result["explicitWin"], [True, False])
        self.raw["pred"][1, 4, 0, 2] = 1
        self.assertFalse(self.summarize()["faster"])

    def test_equal_accuracy_does_not_imply_agreement(self):
        self.raw["pred"][1, 4, 0, :2] = 1
        self.raw["pred"][0, 4, 1, :2] = 1
        self.assertFalse(self.summarize()["faster"])

    def test_tail_latency_and_goodput_are_separate_requirements(self):
        for slow, latency in ((4, 31), (1, 1000)):
            with self.subTest(slow=slow):
                self.raw["completedMs"][1, 4, :slow] = latency
                self.raw["wallMs"][1, 4, :slow] = latency
                result = self.summarize()
                self.assertEqual(result["wallQuantile"][1, 4, 0], 30)
                self.assertFalse(result["faster"])
                self.raw["completedMs"][1, 4] = 30
                self.raw["wallMs"][1, 4] = 30

    def test_invalid_energy_group_is_not_free(self):
        self.raw["mJ"][0, 4, 2] = [-1, 700]
        self.raw["mJ"][1, 3, 0] = [100, 100]
        result = self.summarize()
        eq(result["energyJ"][:, 0], -1)
        self.assertEqual(result["energyJ"][0, 4], -1)
        self.assertEqual(result["energyJ"][1, 3], -1)
        self.assertEqual(result["energyJ"][1, 4], 8)
        self.assertEqual(result["joulesPerCorrect"][1, 4], 8 / 256)
        eq(result["joulesPerCorrect"][:, 5], -1)
        del self.raw["mJ"]
        eq(self.summarize()["energyJ"], -1)

    def test_template_ratio_resamples_entire_groups(self):
        seq = np.arange(1, 9) * 40
        batch = np.arange(8, 0, -1) * 30
        times = self.raw["completedMs"]
        times[0, 4] = np.repeat(seq, 8)[:, None] * np.arange(1, 5) / 4
        times[1, 4] = np.repeat(batch, 8)[:, None]
        self.raw["wallMs"] = times[..., -1].copy()
        result = self.summarize()
        draws = np.random.default_rng(876304).integers(8, size=(4096, 8))
        ratios = batch[draws].sum(1) / seq[draws].sum(1)
        self.assertEqual(result["timeRatio"], 0.75)
        np.testing.assert_allclose(
            result["interval"], np.percentile(ratios, [2.5, 97.5])
        )

    def test_inconsistent_lock_and_completion_trace_rejected(self):
        changed = self.raw["pred"].copy()
        changed[1, 2, 0, 0] ^= 1
        with self.assertRaises(AssertionError):
            score.summarize(self.raw, changed, self.future, self.choice, self.target)
        self.raw["completedMs"][1, 4, 0, 1] += 1
        with self.assertRaises(ValueError):
            self.summarize()

    def test_report_stacks_backbones_after_lock(self):
        other = {k: v.copy() for k, v in self.raw.items()}
        other["pred"][1, 4, 0] = 1
        panels = {
            8763: {"future": self.future},
            8764: {"choice": self.choice},
            8765: self.raw,
            8766: other,
            8767: {"pred": np.stack([self.raw["pred"], other["pred"]])},
        }
        pins = {k: str(k) for k in panels}
        with (
            patch.object(score.data, "read", side_effect=panels.__getitem__),
            patch.object(score.data, "PINS", pins),
            patch.object(
                score, "labels", return_value={"target": self.target}
            ) as labels,
        ):
            meta, result = score.report()
        labels.assert_called_once_with(876301)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(result["hits"].shape, (2, 2, 6))
        self.assertEqual(result["wallQuantile"].shape, (2, 2, 6, 2))
        self.assertEqual(result["match"].shape, (2, 6))
        eq(result["faster"], [True, False])
        eq(result["sourceCounts"], [128, 128])
        eq(result["target"], self.target)
