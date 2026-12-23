"""Synthetic stream arithmetic and gates for the pre-confirmation signal."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaymonitor_score as score


def fixture():
    # Per panel, 16 streams have two eligible transitions, 16 have one,
    # and 16 have none. The second panel has only rising transitions.
    orders = np.repeat(
        [[0, 3, 1, 2], [2, 3, 0, 1], [3, 2, 1, 0], [2, 0, 1, 3]],
        [16, 16, 16, 48],
        axis=0,
    )
    truth = {
        "regime": np.repeat(orders, 32, axis=1),
        "source": np.zeros((96, 128, 8), dtype=np.int8),
    }
    calls = np.zeros((7, 96, 128, 8), dtype=np.int8)
    calls[..., :3] = 1
    choice = np.zeros_like(calls)
    choice[3, :16, 32:40, 0] = 1
    choice[3, 16:32, 64:72, :3] = 1
    choice[4, :16, 64:72, :2] = 1
    # These do not enter the primary comparison.
    choice[5, :16, 40:64, :2] = 1
    choice[5, 32:48, :, :2] = 1
    choice[5, 48:, 96:, :2] = 1
    use = choice.copy()
    return {}, {"choice": choice, "calls": calls, "use": use}, truth


class MonitorScoreTest(unittest.TestCase):
    def test_counts_phase_boundaries_and_eligibility(self):
        records = fixture()
        pins = {i: str(i) for i in range(8785, 8788)}
        with (
            patch.object(score.data, "PINS", pins),
            patch.object(score.data, "read", side_effect=lambda n: records[n - 8785]),
        ):
            meta, out = score.report()
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(out["totals"].shape, (2, 3, 7))
        self.assertEqual(out["phases"].shape, (2, 2, 4, 3, 7))
        np.testing.assert_array_equal(out["episodes"], [[16, 32], [48, 0]])
        np.testing.assert_array_equal(out["totals"][:, 1], 48 * 128 * 3)
        np.testing.assert_array_equal(
            out["phases"][0, 0, :, 0, 5], 16 * np.array([32, 32, 48, 96])
        )
        np.testing.assert_array_equal(
            out["phases"][0, 1, :, 1, 5], 32 * np.array([12, 12, 24, 48])
        )
        np.testing.assert_array_equal(
            out["phases"][0, 1, :, 2, 3], 16 * np.array([12, 12, 0, 0])
        )
        np.testing.assert_array_equal(out["phases"][1, 1], 0)
        np.testing.assert_array_equal(out["delta"], [1 / 6, 1 / 12])
        self.assertEqual(out["signalPass"].shape, ())
        self.assertTrue(out["signalPass"])

    def test_paired_ratios_resample_complete_streams(self):
        result = score.summarize(*fixture())
        draws = np.random.default_rng(878597).integers(48, size=(4096, 48))
        two = (draws < 16).sum(1)
        one = ((draws >= 16) & (draws < 32)).sum(1)
        n = 64 * (2 * two + one)
        expected = np.array([8 * two + 24 * one, 16 * two]) / n
        np.testing.assert_array_equal(
            result["interval"], np.quantile(expected, [0.025, 0.975], axis=1).T
        )

    def test_strict_signal_and_separate_selective_gates(self):
        records = fixture()
        logs = records[1]
        logs["choice"][4] = logs["choice"][5]
        logs["choice"][1:3, :, 0, 0] = 1
        logs["calls"][1, 50, 0, 2] = 0
        result = score.summarize(*records)
        self.assertFalse(result["signalPass"])
        np.testing.assert_array_equal(result["interval"][1], [0.0, 0.0])
        np.testing.assert_array_equal(result["selectivePass"], [True, False])
        logs["choice"][2, :48] = 0
        logs["calls"][6, 50, 0, 2] = 0
        np.testing.assert_array_equal(
            score.summarize(*records)["selectivePass"], [False, True]
        )

    def test_bad_regime_and_empty_denominator(self):
        records = fixture()
        records[2]["regime"][0, 31] = 3
        with self.assertRaises(ValueError):
            score.summarize(*records)
        with self.assertRaises(ValueError):
            score.estimate(np.zeros((48, 7)), np.zeros(48))
