"""Synthetic audit of repeated batches, timing ratios and reader accounting."""

import unittest

import numpy as np
import rtm_repair_memodaydefer_stats as stats


def fixture():
    step = np.arange(4)[:, None]
    row = np.arange(256)
    truth = (step + row) % 8
    measured = np.stack([truth] * 4)
    measured[1] ^= row <= step
    measured[2] ^= 1
    reference = measured.copy()
    reference[1] = truth
    reference[3] ^= row >= 256 - step
    batch = np.arange(1, 129)[:, None]
    arm = np.array([1, 2, 5, 0.5])
    time = np.empty((128, 4, 4), dtype=np.float64)
    time[..., 0] = batch * arm
    time[..., 1] = 8 * np.repeat(step + 1, 32, axis=0) * arm
    time[..., 2] = batch * arm * 2**20
    time[..., 3] = (batch * arm + 10) * 2**20
    return (
        {"time": time, "timedPred": measured.reshape(4, 128, 8).swapaxes(0, 1)},
        reference,
        truth,
    )


class DeferTest(unittest.TestCase):
    def test_group_metrics(self):
        raw, ref, truth = fixture()
        for fn in (stats.summarize, stats.recount):
            v = fn(raw, ref, truth)
            size = np.array([1024, 256, 256, 256, 256, 768])
            missed = np.array([10, 1, 2, 3, 4, 7])
            empty = np.zeros_like(size)
            self.assertEqual(v["hits"].dtype, np.int64)
            self.assertEqual(v["mismatch"].dtype, np.int64)
            np.testing.assert_array_equal(
                v["hits"], np.column_stack((size, size - missed, empty, size))
            )
            np.testing.assert_array_equal(
                v["mismatch"],
                np.column_stack((empty, missed, empty, missed - size // 256)),
            )
            arm = np.array([1, 2, 5, 0.5])
            phase = np.array([2.5, 1, 2, 3, 4, 7 / 3])
            np.testing.assert_allclose(v["cpuMs"], phase[:, None] * arm)
            maxima = np.array([128, 32, 64, 96, 128, 128])[:, None] * arm
            np.testing.assert_array_equal(v["incrementMiB"], maxima)
            np.testing.assert_array_equal(v["peakMiB"], maxima + 10)
            elapsed = (size / 8) * (32 * phase - 15.5)
            np.testing.assert_allclose(v["wallMs"], elapsed[:, None] * arm)
            np.testing.assert_allclose(
                v["correctPerSecond"], 1000 * v["hits"] / v["wallMs"]
            )
            self.assertEqual(v["batchMs"].shape, (6, 4, 2))
            np.testing.assert_allclose(v["batchMs"][1], arm[:, None] * [16.5, 30.45])
            np.testing.assert_allclose(
                v["interval"], np.broadcast_to((1 / arm[1:])[:, None], (6, 3, 2))
            )

    def test_same_batch_indices_across_passes(self):
        raw, ref, truth = fixture()
        rng = np.random.default_rng(369)
        wall = rng.uniform(0.1, 10.0, (128, 4))
        # The first and follow-up contributions cancel exactly for each batch.
        # Independent resampling would make the clean interval spuriously wide.
        wall[:32, 0] = np.arange(1, 33)
        wall[32:64, 0] = np.arange(32, 0, -1)
        wall[96:, 0] = 3
        wall[:, 1] = 12
        raw["time"][..., 0] = wall
        raw["time"][..., 1] = rng.random((128, 4))
        raw["time"][:, 3, 2:] = 0
        actual = stats.summarize(raw, ref, truth)
        replay = stats.recount(raw, ref, truth)
        self.assertEqual(actual.keys(), replay.keys())
        for key, values in actual.items():
            np.testing.assert_allclose(values, replay[key], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(actual["interval"][5, 0], [1, 1])
        draws = np.random.default_rng(871903).integers(32, size=(4096, 32))
        totals = sum(wall[start + draws].sum(axis=1) for start in (0, 32, 64, 96))
        ratio = totals[:, 0] / totals[:, 2]
        np.testing.assert_allclose(
            actual["interval"][0, 1], np.percentile(ratio, [2.5, 97.5])
        )
        self.assertLess(actual["interval"][0, 1, 0], actual["interval"][0, 1, 1])

    def test_invalid_measurements_or_dates(self):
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
