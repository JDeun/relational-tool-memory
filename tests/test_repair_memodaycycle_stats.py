"""Synthetic cycle costs, differing reference errors and paired batch draws."""

import unittest

import numpy as np
import rtm_repair_memodaycycle_stats as stats


def fixture():
    phase = np.arange(8)[:, None]
    row = np.arange(128)
    target = (phase + row) % 8
    measured = np.stack([target] * 4)
    measured[1] ^= row <= phase
    measured[2] ^= 1
    expected = measured.copy()
    expected[1] = target
    expected[3] ^= row >= 128 - phase
    batch = np.arange(1, 129)[:, None]
    arm = np.array([1, 2, 5, 0.5])
    t = np.empty((128, 4, 4), dtype=np.float64)
    t[..., 0] = batch * arm
    t[..., 1] = 8 * np.repeat(phase + 1, 16, axis=0) * arm
    t[..., 2] = batch * arm * 2**20
    t[..., 3] = (batch * arm + 10) * 2**20
    return (
        {"time": t, "timedPred": measured.reshape(4, 128, 8).swapaxes(0, 1)},
        expected,
        target,
    )


class CycleTest(unittest.TestCase):
    def test_counts_costs_and_paired_ratios(self):
        raw, ref, truth = fixture()
        for fn in (stats.summarize, stats.recount):
            v = fn(raw, ref, truth)
            size = np.array([1024, 128, 256, 256, 256, 128, 768])
            missed = np.array([36, 1, 8, 10, 12, 5, 30])
            empty = np.zeros_like(size)
            self.assertEqual(v["hits"].dtype, np.int64)
            self.assertEqual(v["mismatch"].dtype, np.int64)
            np.testing.assert_array_equal(
                v["hits"], np.column_stack((size, size - missed, empty, size))
            )
            np.testing.assert_array_equal(
                v["mismatch"],
                np.column_stack((empty, missed, empty, missed - size // 128)),
            )
            arm = np.array([1, 2, 5, 0.5])
            phase = np.array([4.5, 1, 4, 5, 6, 5, 5])
            np.testing.assert_array_equal(v["cpuMs"], phase[:, None] * arm)
            maxima = np.array([128, 16, 96, 112, 128, 80, 128])[:, None] * arm
            np.testing.assert_array_equal(v["incrementMiB"], maxima)
            np.testing.assert_array_equal(v["peakMiB"], maxima + 10)
            elapsed = (size / 8) * (16 * phase - 7.5)
            np.testing.assert_array_equal(v["wallMs"], elapsed[:, None] * arm)
            np.testing.assert_allclose(
                v["correctPerSecond"], 1000 * v["hits"] / v["wallMs"]
            )
            self.assertEqual(v["batchMs"].shape, (7, 4, 2))
            np.testing.assert_allclose(v["batchMs"][1], arm[:, None] * [8.5, 15.25])
            np.testing.assert_allclose(
                v["interval"], np.broadcast_to((1 / arm[1:])[:, None], (7, 3, 2))
            )

    def test_independent_pass_sampling_and_recount(self):
        raw, ref, truth = fixture()
        rng = np.random.default_rng(786)
        wall = rng.uniform(0.1, 10.0, (128, 4))
        raw["time"][..., 0] = wall
        raw["time"][..., 1] = rng.random((128, 4))
        raw["time"][:, 3, 2:] = 0
        actual = stats.summarize(raw, ref, truth)
        replay = stats.recount(raw, ref, truth)
        self.assertEqual(actual.keys(), replay.keys())
        for key, values in actual.items():
            np.testing.assert_allclose(values, replay[key], rtol=1e-12, atol=1e-12)
        draws = np.random.default_rng(869502).integers(16, size=(4096, 8, 16))
        restored = wall[48 + draws[:, 3]].sum(axis=1) + wall[112 + draws[:, 7]].sum(
            axis=1
        )
        ratio = restored[:, 0] / restored[:, 2]
        np.testing.assert_allclose(
            actual["interval"][4, 1], np.percentile(ratio, [2.5, 97.5])
        )
        self.assertLess(actual["interval"][4, 1, 0], actual["interval"][4, 1, 1])

    def test_reject_invalid_time_or_day_codes(self):
        raw, ref, truth = fixture()
        t, pred = raw["time"], raw["timedPred"]
        bad_times = [t[1:], t.astype(np.float32)]
        for col, value in (
            (0, 0),
            (1, -1),
            (1, np.nan),
            (2, t[0, 0, 3] + 1),
            (3, np.inf),
        ):
            broken = t.copy()
            broken[0, 0, col] = value
            bad_times.append(broken)
        for fn in (stats.summarize, stats.recount):
            for value in bad_times:
                with self.assertRaises(ValueError):
                    fn({**raw, "time": value}, ref, truth)
            for i, array in enumerate((pred, ref, truth)):
                for bad in (array[1:], array.astype(np.int32), array + 8, array - 1):
                    vals = [pred, ref, truth]
                    vals[i] = bad
                    with self.assertRaises(ValueError):
                        fn({**raw, "timedPred": vals[0]}, vals[1], vals[2])
