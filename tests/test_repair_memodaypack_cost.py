"""Test four paired latency contrasts and the actual equal-length batching rule."""

import unittest

import numpy as np
import rtm_repair_memodaypack_cost as cost
import rtm_repair_memomatrix_live as live
from test_repair_memodayselect_cost import fixture as select_fixture


def fixture():
    raw, target, parity = select_fixture()
    del raw["timedMask"], raw["secondCount"]
    lengths = np.random.default_rng(67).integers(5, 11, size=(256, 2))
    lengths[:8] = 11
    lengths[8:16] = np.column_stack([np.arange(1, 9)] * 2)
    lengths[16:24] = np.arange(1, 17).reshape(8, 2)
    lengths[24:32] = np.array([5, 6] + [7] * 10 + [9] * 4).reshape(8, 2)
    raw["lengths"] = lengths
    raw["forwards"] = cost._counts(lengths)
    raw["time"][:, :, 0] = np.arange(1, 33)[:, None] * [20, 21, 10, 20]
    return raw, target, parity


class CostTests(unittest.TestCase):
    def test_live_batching(self):
        raw, target, parity = fixture()
        self.assertEqual(cost._BATCH, live._BATCH)

        def calls(rows):
            return sum(1 for _ in live._batches([[1] * int(k) for k in rows], "cpu"))

        for batch, count in zip(
            raw["lengths"].reshape(32, 8, 2), raw["forwards"], strict=True
        ):
            grouped = calls(batch.ravel())
            split = sum(calls(x) for x in batch.T)
            np.testing.assert_array_equal(count, [grouped, split, grouped, split])
        out = cost.summarize(raw, target, parity)
        np.testing.assert_array_equal(out["forwards"], raw["forwards"].sum(0))
        np.testing.assert_array_equal(out["hits"], [256, 128, 256, 0])
        np.testing.assert_allclose(out["correctPerSecond"], out["rps"] * [1, 0.5, 1, 0])
        np.testing.assert_array_equal(out["cpuMs"], 2)
        np.testing.assert_array_equal(out["incrementMiB"], 1)
        np.testing.assert_array_equal(out["peakMiB"], 3)

    def test_contrasts_and_threshold(self):
        raw, target, parity = fixture()
        row = cost.summarize(raw, target, parity)
        np.testing.assert_allclose(row["change"], [5, 100, -50, -100 / 21])
        np.testing.assert_array_equal(row["clear"], [False, True, True, False])
        for column in row["interval"].T:
            np.testing.assert_allclose(column, row["change"])
        raw["time"][:, :, 0] = [1, 0.95, 1.05, 1]
        self.assertFalse(cost.summarize(raw, target, parity)["clear"][:3].any())

    def test_veto_and_nonconstant_time(self):
        raw, target, parity = fixture()
        raw["time"][:, :, 0] *= np.random.default_rng(98).uniform(
            0.9, 1.1, size=(32, 4)
        )
        parity[2] = False
        row = cost.summarize(raw, target, parity)
        np.testing.assert_array_equal(row["eligible"], [True, False, False, True])
        self.assertFalse(row["clear"][1:3].any())
        self.assertTrue((row["interval"][:, 0] < row["interval"][:, 1]).all())

    def test_reject_invalid_raw(self):
        for key in (
            "plan",
            "calls",
            "timedOrder",
            "forwards",
            "lengths",
            "timedPred",
            "time",
        ):
            with self.subTest(key=key):
                args = fixture()
                x = args[0][key]
                x.flat[0] = (
                    0
                    if key in ("lengths", "time")
                    else 8
                    if key == "timedPred"
                    else x.flat[0] ^ 1
                )
                with self.assertRaises(ValueError):
                    cost.summarize(*args)
        args = fixture()
        args[0]["forwards"][[0, 1]] = args[0]["forwards"][[1, 0]]
        with self.assertRaises(ValueError):
            cost.recount(*args)
