"""Synthetic replay of the CPU summary. No registered outcomes are read."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_adaptivecheck as replay


class AdaptiveAudit(unittest.TestCase):
    def run_audit(self, change=None):
        seed = 11
        rng = np.random.default_rng(seed)
        slot = np.arange(32).reshape(8, 4)
        flip = rng.integers(2, size=8)
        layout = np.stack([rng.permutation(row) for row in slot]).T
        for row in layout:
            rng.shuffle(row)
        order = np.stack([rng.permutation(8) for _ in range(4)])
        target = (layout % 2) == flip[layout // 4]
        grid = np.broadcast_to(np.where(target, 1.0, -1.0), (2, 4, 4, 8)).astype(
            np.float32
        )
        grid[0, :, :, 2] *= -0.1
        grid[1, 0, :, 2] *= -1.0
        one = np.ones((2, 4, 4), np.int64)
        data = {
            "layout": layout,
            "order": order,
            "scores": grid,
            "pick": one[0] * 2,
            "ns": np.stack([one[0] * 5, one[1] * 10]) * 10**9,
            "baseline": one * 10 * 2**20,
            "peak": one * 12 * 2**20,
            "repeat": grid[1, :, :, 2].copy(),
            "extra": one[0] * 4 * 10**9,
            "joint": one[0] * 12 * 2**20,
        }
        count = np.array([[28] * 4, [28, 32, 32, 32], [28, 32, 32, 32]])
        times = np.repeat([[20.0], [40.0], [36.0]], 4, 1)
        summary = {
            "hits": count.tolist(),
            "seconds": times.tolist(),
            "perCorrect": (times / count).tolist(),
            "peakMiB": np.full((3, 4), 12.0).tolist(),
            "rerunPercentSaved": [10.0] * 4,
            "kept": [True] * 4,
            "beatsDirect": [False] * 2,
            "rescued": [0, 4, 4, 4],
            "harmed": [0] * 4,
            "internal": False,
        }
        if change:
            change(data, summary)
        with patch.dict(replay.EXPECTED, {"seed": seed}):
            return replay.check(data, summary)

    def test_timing_and_pairing(self):
        report = self.run_audit()
        self.assertEqual(report["medianBatchMs"][2], [9000.0] * 4)
        self.assertEqual(report["paired"][2][0], [28, 4, 0, 0])
        self.assertEqual(report["languageHits"][2][3], [16, 16])
        self.assertEqual(report["extraPeakMiB"][2], [2.0] * 4)

    def test_reject_changes(self):
        for change in [
            lambda data, summary: data["repeat"].fill(0),
            lambda data, summary: data["pick"].fill(0),
            lambda data, summary: summary.update(seconds=np.full((3, 4), 40.0)),
            lambda data, summary: summary.update(internal=True),
        ]:
            with self.assertRaises(AssertionError):
                self.run_audit(change)
