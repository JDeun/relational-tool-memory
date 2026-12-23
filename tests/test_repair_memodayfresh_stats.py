"""Synthetic measurements for timed correctness, storage and paired wall ratios."""

import unittest

import numpy as np
from rtm_repair_memodayfresh_stats import recount, summarize


class FreshStatsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(180)
        self.target = rng.integers(8, size=256)
        self.expected = np.tile(self.target, (4, 1))
        answers = self.expected.copy()
        answers[1, [7, 8, 255]] ^= 1
        answers[2] ^= 1
        self.expected[2] ^= 1
        self.expected[3, 11] ^= 1
        time = np.zeros((32, 4, 4))
        scale = np.arange(1, 5)
        time[..., 0] = np.arange(1, 33)[:, None] * scale
        time[..., 1] = 8 * scale
        time[2, :, 2] = scale * 2**19
        time[..., 3] = 8 * 2**20
        time[18, :, 3] += scale * 2**20
        self.raw = {"time": time, "timedPred": answers.reshape(4, 32, 8).swapaxes(0, 1)}

    def _both(self):
        args = self.raw, self.expected, self.target
        a, b = summarize(*args), recount(*args)
        self.assertEqual(a.keys(), b.keys())
        for k, v in a.items():
            np.testing.assert_allclose(v, b[k], atol=1e-10, rtol=0, err_msg=k)
        return a

    def test_timed_answers_and_units(self):
        out = self._both()
        scale = np.arange(1, 5)
        np.testing.assert_array_equal(out["hits"], [256, 253, 0, 256])
        np.testing.assert_array_equal(out["mismatch"], [0, 3, 0, 1])
        np.testing.assert_array_equal(out["wallMs"], 528 * scale)
        np.testing.assert_array_equal(out["cpuMs"], scale)
        np.testing.assert_allclose(out["batchMs"], scale[:, None] * [16.5, 30.45])
        np.testing.assert_allclose(
            out["correctPerSecond"], 1000 * out["hits"] / (528 * scale)
        )
        np.testing.assert_array_equal(out["incrementMiB"], scale / 2)
        np.testing.assert_array_equal(out["peakMiB"], 8 + scale)
        np.testing.assert_array_equal(
            out["interval"], np.repeat(1 / scale[1:, None], 2, axis=1)
        )

    def test_ratio_of_sums_shares_batch_ids(self):
        time = self.raw["time"]
        time[:9, :, 0] = [9, 1, 2, 9]
        time[9:, :, 0] = [1, 3, 1, 1]
        out = self._both()
        ids = np.random.default_rng(868801).integers(32, size=(4096, 32))
        k = (ids < 9).sum(axis=1)
        numerator = 32 + 8 * k
        ratios = np.stack(
            (numerator / (96 - 2 * k), numerator / (32 + k), np.ones(len(k)))
        )
        np.testing.assert_array_equal(
            out["interval"], np.quantile(ratios, [0.025, 0.975], axis=1).T
        )

    def test_invalid_timings_and_panels(self):
        raw, y, ref = self.raw, self.target, self.expected
        for fn in (summarize, recount):
            for index, value in ((0, 0), (1, -1), (2, np.inf), (3, np.nan), (3, 0)):
                t = raw["time"].copy()
                t[2, 0, index] = value
                with self.assertRaises(ValueError):
                    fn({**raw, "time": t}, ref, y)
            for args in (
                (raw, ref[:, :-1], y),
                (raw, ref, y.astype(float)),
                (raw, ref + 8, y),
                ({**raw, "timedPred": raw["timedPred"][:, :3]}, ref, y),
                ({**raw, "time": raw["time"].astype(np.float32)}, ref, y),
            ):
                with self.assertRaises(ValueError):
                    fn(*args)
