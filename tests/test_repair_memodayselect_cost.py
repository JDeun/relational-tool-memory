"""Check the R8589 queue, wall-time contrasts and parity veto."""

import unittest

import numpy as np
import rtm_repair_memodayselect_cost as cost
from rtm_repair_memodayprofile_data import schedule


def fixture():
    rng = np.random.default_rng(858404)
    order = rng.permutation(np.tile(np.arange(32), 8)).reshape(32, 8)
    target = np.random.default_rng(123).integers(0, 8, (256, 32))
    truth = target[np.arange(256), order.ravel()].reshape(32, 1, 8)
    pred = np.repeat(truth, 4, axis=1)
    pred[:16, 1, :] ^= 1
    pred[:, 3, :] ^= 2
    mask = np.arange(8) < np.array([2, 2, 8, 0])[:, None]
    time = np.empty((32, 4, 4))
    time[:, :, 0] = np.arange(1, 33)[:, None] * [21, 20, 42, 10]
    time[:, :, 1:] = [16, 2**20, 3 * 2**20]
    return (
        {
            "time": time,
            "timedOrder": order,
            "timedPred": pred,
            "timedMask": np.tile(mask, (32, 1, 1)),
            "calls": np.array(2304),
            "secondCount": np.array([72, 72, 288, 0]),
            "plan": schedule(rng, 32),
        },
        target,
        np.ones(4, dtype=bool),
    )


class CostTests(unittest.TestCase):
    def test_paired_ratios_and_exact_threshold(self):
        row = cost.summarize(*fixture())
        np.testing.assert_allclose(row["change"], [5, -50, -100 * 22 / 42, 110])
        for column in row["interval"].T:
            np.testing.assert_allclose(column, row["change"])
        np.testing.assert_array_equal(row["clear"], [False, True, True, True])
        np.testing.assert_array_equal(row["hits"], [256, 128, 256, 0])
        np.testing.assert_allclose(row["correctPerSecond"], row["rps"] * [1, 0.5, 1, 0])
        np.testing.assert_allclose(
            row["rps"], 256000 / (528 * np.array([21, 20, 42, 10]))
        )
        np.testing.assert_array_equal(row["cpuMs"], 2)
        np.testing.assert_array_equal(row["peakMiB"], 3)
        np.testing.assert_array_equal(row["incrementMiB"], 1)

    def test_strict_five_percent_in_raw_timer_units(self):
        for ratio in (0.95, 1.05):
            args = fixture()
            args[0]["time"][:, :, 0] = [ratio, 1, 1, 1]
            self.assertFalse(cost.summarize(*args)["clear"].any())

    def test_parity_veto_and_nonconstant_times(self):
        raw, target, parity = fixture()
        parity[2] = False
        raw["time"][:, :, 0] *= np.random.default_rng(67).uniform(0.9, 1.1, (32, 4))
        row = cost.summarize(raw, target, parity)
        np.testing.assert_array_equal(row["eligible"], [True, False, False, True])
        np.testing.assert_array_equal(row["clear"][1:], [False, False, True])
        self.assertTrue((row["interval"][:, 0] < row["interval"][:, 1]).all())

    def test_reject_invalid_times_and_allocations(self):
        for column, value in (
            (0, 0),
            (0, np.nan),
            (1, -1),
            (1, np.inf),
            (2, 0.1),
            (2, 4 * 2**20),
            (3, -1),
        ):
            with self.subTest(column=column, value=value):
                args = fixture()
                args[0]["time"][1, 1, column] = value
                with self.assertRaises(ValueError):
                    cost.summarize(*args)

    def test_reject_panel_and_budget_changes(self):
        for key in (
            "timedMask",
            "calls",
            "secondCount",
            "plan",
            "timedPred",
            "timedOrder",
        ):
            with self.subTest(key=key):
                args = fixture()
                array = args[0][key]
                array.flat[0] = 8 if key == "timedPred" else not array.flat[0]
                with self.assertRaises(ValueError):
                    cost.summarize(*args)
