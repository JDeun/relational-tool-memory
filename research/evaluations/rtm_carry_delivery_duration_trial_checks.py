"""Validate R1983 treatment alignment, prefix causality and adoption gates."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_duration_trial as trial
import torch


class DurationTrialTests(unittest.TestCase):
    def test_secondary_controls(self):
        names = trial.seal.NAMES
        mask = np.arange(128) % 2 == 0
        phase = np.broadcast_to(np.arange(64) % 4 + 1, (128, 64))
        costs = np.full((8, 52, 128, 64), 0.2)
        costs[:, 0] = 0.18
        h = np.full((50, 8), 0.125)
        with patch.object(trial.old, "draws", return_value=np.ones((4, 128))):

            def assess():
                return trial.grade(costs, h, phase, mask, ~mask, 198301)

            self.assertTrue(assess()["pass"])
            costs[:, names.index("duration_direct")] = 0.179
            result = assess()
            self.assertTrue(result["replicated"])
            self.assertFalse(result["pass"])
            self.assertAlmostEqual(result["secondary"]["adaptive"]["mean"], 0.02)
            for key in ("contrast_internal", "adaptive"):
                i = names.index(key)
                costs[:, i] = 0.18
                self.assertFalse(assess()["replicated"])
                costs[:, i] = 0.2
            costs[:, names.index("duration_direct")] = 0.2
            costs[0, 0] = 0.201
            self.assertFalse(assess()["gates"]["original"])
            costs[0, 0] = 0.18
            result = trial.grade(costs, h, np.zeros_like(phase), mask, ~mask, 198302)
            self.assertFalse(result["pass"] or result["gates"]["protected"])
            self.assertTrue(result["gates"]["margin"])

    def test_prefix_and_arms(self):
        frozen = trial.seal.frozen
        names = trial.seal.NAMES
        x = torch.zeros(256, 254, 2, 8, dtype=torch.float64)
        x[..., 1, 5] = 0.009
        scores = np.zeros((30, 256, 254))
        rank = np.full((256, 12, 256), 7)
        rank[:, 4:] = np.arange(8)[:, None]
        direct = np.stack([rank, rank], axis=1)
        for k, j in enumerate((0, 1, 2, 3, 4)):
            n = 2**j
            scores[k * 6, :, 2 * n - 2 : 3 * n - 2] = 1
        decisions = frozen.decide(x, scores, direct)
        for name, j in (
            ("duration_internal", 0),
            ("contrast_internal", 1),
            ("centered_internal", 2),
            ("advantage_internal", 3),
            ("paired_internal", 3),
            ("internal", 4),
        ):
            observed = decisions[:, :, names.index(name)]
            np.testing.assert_array_equal(
                observed,
                np.broadcast_to(
                    np.where(np.arange(256) & (1 << j), 7, j), observed.shape
                ),
            )
        self.assertTrue((decisions[:, :, names.index("duration_direct")] == 7).all())
        self.assertTrue(
            (
                decisions[:, :, names.index("reversed_internal")]
                == np.where(np.arange(256) & 8, 3, 7)
            ).all()
        )
        np.testing.assert_array_equal(decisions[:, :, 38:], direct)
        # Corrupt a future-dependent location in an earlier fixed-time arm.
        direct[0, 1, 5, -1] = 0
        with self.assertRaises(AssertionError):
            frozen.decide(x, scores, direct)

    def test_weights_and_sources(self):
        frozen = trial.seal.frozen
        frozen.verify_weights()
        self.assertEqual(len(list(frozen.params())), 30)
        self.assertEqual(len(trial.seal.VERSIONS), 8)
        self.assertEqual(frozen.NAMES[0], "duration_internal")
        self.assertEqual(frozen.NAMES[38], "adaptive")
        self.assertEqual(frozen.NAMES[-2:], ("mixture", "interval"))
        for f in trial.seal.paths():
            if f.suffix == ".py":
                self.assertTrue(f.is_file(), f)
