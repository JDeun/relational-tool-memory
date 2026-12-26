"""Independent checks on the allocation and separate primary/secondary gates."""

import unittest

import numpy as np
import rtm_carry_delivery_timing_trial as trial
import torch


class TimingTrialTests(unittest.TestCase):
    def test_secondary_is_separate(self):
        names = trial.seal.NAMES
        costs = np.full((8, len(names), 128, 64), 0.2)
        costs[:, names.index("fixed4")] = 0.23
        costs[:, names.index("adaptive")] = 0.17
        costs[:, 0] = 0.18
        phase = np.broadcast_to(np.arange(64) % 4 + 1, (128, 64))
        matched = np.arange(128) % 2 == 0
        h = np.full((25, 8), 0.125)
        result = trial.grade(costs, h, phase, matched, ~matched, 195301)
        self.assertTrue(result["replicated"])
        self.assertFalse(result["pass"])
        self.assertAlmostEqual(result["secondary"]["fixed4"]["mean"], 0.06)
        self.assertAlmostEqual(
            result["cases"]["mixture"]["gain"]["adaptive"]["mean"], -0.01
        )
        self.assertEqual(result["protected"]["change"]["n"], 1024)

    def test_missing_segment_fails(self):
        risk = np.full((8, 27, 128, 64), 0.17)
        risk[:, 0] = 0.15
        mask = np.arange(128) % 2 == 0
        result = trial.grade(
            risk, np.full((25, 8), 0.125), np.zeros((128, 64), int), mask, ~mask, 195302
        )
        self.assertTrue(result["gates"]["paired"])
        self.assertFalse(result["gates"]["protected"] or result["pass"])

    def test_action_alignment(self):
        frozen = trial.seal.frozen
        x = torch.zeros(256, 254, 2, 8, dtype=torch.float64)
        x[:, :, 1, 5] = 0.009
        scores = np.zeros((12, 256, 254))
        scores[0, :, 0:2] = 1
        scores[6, :, 2:6] = 1
        rank = np.full((256, 12, 256), 7)
        rank[:, 4:] = np.arange(8)[:, None]
        direct = np.stack((rank, rank), axis=1)
        d = frozen.decide(x, scores, direct)
        for name, value in (
            ("advantage_internal", 0),
            ("internal", 1),
            ("adaptive", 7),
            ("fixed4", 3),
        ):
            self.assertTrue((d[:, :, trial.seal.NAMES.index(name)] == value).all())
        self.assertTrue((d[:, :, 13:] == direct).all())
        for i, k in enumerate(
            (
                "advantage_internal",
                "threshold",
                "internal",
                "adaptive",
                "mixture",
                "interval",
            )
        ):
            self.assertEqual(trial.seal.NAMES.index(k), (0, 6, 7, 13, 25, 26)[i])
