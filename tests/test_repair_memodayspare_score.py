"""Synthetic tests of the cost and transition gates in the spare-probe study."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayspare_score as score


def fixture():
    blocks = np.repeat(
        [[3, 0, 1, 2], [0, 3, 1, 2], [1, 3, 2, 0], [2, 3, 1, 0]],
        [12, 24, 12, 48],
        axis=0,
    )
    truth = {
        "regime": blocks.repeat(32, axis=1).astype(np.int8),
        "source": np.zeros((96, 128, 8), dtype=np.int8),
    }
    calls = np.zeros((7, 96, 128, 8), dtype=np.int8)
    calls[..., :3] = 1
    choice = np.zeros_like(calls)
    # Recovery16 wins against original16 by 8 or 16 policies per recovery.
    # Against monitor16, it wins by 24 or 0 policies.
    choice[1, :12, 32:40, 0] = 1
    choice[1, 12:36, 64:72, :2] = 1
    choice[3, :12, 32:40, :3] = 1
    # None of these errors belongs to the primary recovery window.
    choice[5, 12:48, 32:40, :3] = 1
    choice[5, :12, 40:64, 0] = 1
    choice[5, 36:48, 64:72, :2] = 1
    choice[5, 48:, 64:72, :3] = 1
    return {}, {"choice": choice, "calls": calls, "use": choice.copy()}, truth


class SpareScoreTest(unittest.TestCase):
    def test_panel_direction_timing_and_reporting(self):
        records = fixture()
        pins = {k: str(k) for k in range(8790, 8793)}
        with (
            patch.object(score.data, "PINS", pins),
            patch.object(score.data, "read", side_effect=lambda n: records[n - 8790]),
        ):
            meta, result = score.report()
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(meta["run"], 8793)
        np.testing.assert_array_equal(result["episodes"], [[36, 36], [0, 48]])
        self.assertEqual(result["phases"].shape, (2, 2, 4, 3, 7))
        self.assertEqual(result["totals"].shape, (2, 3, 7))
        np.testing.assert_array_equal(result["totals"][:, 1], 48 * 128 * 3)
        phases = result["phases"]
        np.testing.assert_array_equal(
            phases[0, 0, :, 2, 5], 36 * np.array([12, 12, 0, 0])
        )
        np.testing.assert_array_equal(
            phases[0, 1, :, 1, 5], 36 * np.array([12, 12, 24, 48])
        )
        np.testing.assert_array_equal(
            phases[0, 1, :, 0, 5],
            36 * np.array([32, 32, 64, 128]) - 12 * np.array([0, 0, 8, 16]),
        )
        np.testing.assert_array_equal(phases[1, 0], 0)
        np.testing.assert_array_equal(
            phases[1, 1, :, 2, 5], 48 * np.array([12, 12, 0, 0])
        )
        np.testing.assert_array_equal(result["delta"], [5 / 24, 1 / 8])
        self.assertEqual(result["signalPass"].shape, ())
        self.assertTrue(result["signalPass"])

    def test_paired_draws_count_only_recoveries(self):
        draws = np.random.default_rng(879097).integers(48, size=(4096, 48))
        first = (draws < 12).sum(1)
        second = ((draws >= 12) & (draws < 36)).sum(1)
        estimates = np.array([8 * first + 16 * second, 24 * first]) / (
            64 * (first + second)
        )
        interval = np.quantile(estimates, [0.025, 0.975], axis=1).T
        result = score.summarize(*fixture())
        np.testing.assert_array_equal(result["interval"], interval)

    def test_adoption_is_paired_by_window_and_panel(self):
        records = fixture()
        logs = records[1]
        logs["choice"].fill(0)
        logs["choice"][1:3, :, 0, 0] = 1
        logs["calls"][2, 0, 0, 2] = 0  # Recovery4 uses one more call.
        logs["choice"][1, 48:, 0, 0] = 0  # Equal hits do not qualify.
        logs["calls"][6, 48, 0, 2] = 0
        result = score.summarize(*records)
        np.testing.assert_array_equal(result["adopt"], [[True, False], [False, True]])
        self.assertFalse(result["signalPass"])

    def test_requires_both_controls_and_eligible_recoveries(self):
        records = fixture()
        records[1]["choice"][3] = records[1]["choice"][5]
        self.assertFalse(score.summarize(*records)["signalPass"])
        records[2]["regime"][:48] = records[2]["regime"][36]
        with self.assertRaises(ValueError):
            score.summarize(*records)
