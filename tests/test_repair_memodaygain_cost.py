"""Check measured totals, queue parity and registered timing comparisons."""

import unittest

import numpy as np
import rtm_repair_memodaygain_cost as cost
from test_repair_memodayselect_cost import fixture as prior


def fixture():
    raw, target, parity = prior()
    raw["timedMask"][:, 3] = True
    raw["secondCount"][3] = 288
    # All 16 views have the same length in each batch, increasing across batches.
    raw["forwards"] = np.full((32, 4), 2, dtype=np.int64)
    raw["tokenCount"] = np.arange(1, 33)[:, None] * [10, 10, 16, 16]
    return raw, target, parity


class GainCostTest(unittest.TestCase):
    def test_registered_contrasts_and_warmup_exclusion(self):
        row = cost.summarize(*fixture())
        np.testing.assert_allclose(row["change"], [5, -50, 110, -100 * 22 / 42])
        for values in row["interval"].T:
            np.testing.assert_allclose(values, row["change"])
        np.testing.assert_array_equal(row["clear"], [False, True, True, True])
        np.testing.assert_array_equal(row["forwards"], [64] * 4)
        np.testing.assert_array_equal(
            row["tokenCount"], 528 * np.array([10, 10, 16, 16])
        )
        np.testing.assert_array_equal(row["secondCount"], [72, 72, 288, 288])
        np.testing.assert_array_equal(row["hits"], [256, 128, 256, 0])
        np.testing.assert_allclose(row["correctPerSecond"], row["rps"] * [1, 0.5, 1, 0])
        np.testing.assert_allclose(
            row["rps"], 256000 / (528 * np.array([21, 20, 42, 10]))
        )
        np.testing.assert_array_equal(row["cpuMs"], 2)
        np.testing.assert_array_equal(row["peakMiB"], 3)
        np.testing.assert_array_equal(row["incrementMiB"], 1)

    def test_recount_paired_resampling_and_reader_veto(self):
        raw, target, parity = fixture()
        parity[2] = False
        raw["time"][:, :, 0] *= np.random.default_rng(67).uniform(0.8, 1.2, (32, 4))
        out = cost.summarize(raw, target, parity)
        np.testing.assert_array_equal(out["eligible"], [True, False, True, False])
        np.testing.assert_array_equal(out["clear"][1:], [False, True, False])
        draw = np.random.default_rng(860505).integers(32, size=(4096, 32))
        wall = raw["time"][draw, :, 0].sum(1)
        for i, (a, b) in enumerate(((0, 1), (0, 2), (0, 3), (1, 2))):
            expected = np.percentile(100 * (wall[:, a] / wall[:, b] - 1), [2.5, 97.5])
            np.testing.assert_allclose(expected, out["interval"][i])

    def test_reject_impossible_budgets_and_unmatched_full_readers(self):
        for field, index, value in (
            ("forwards", (1, 0), 1),
            ("forwards", (2, 1), 11),
            ("forwards", (1, 2), 17),
            ("forwards", (3, 3), 3),
            ("tokenCount", (0, 0), 9),
            ("tokenCount", (0, 1), 11),
            ("tokenCount", (1, 3), 33),
            ("tokenCount", (1, 1), 21),
            ("secondCount", 3, 0),
            ("timedMask", (0, 3, 0), False),
            ("calls", (), 2303),
            ("time", (2, 3, 0), np.nan),
            ("time", (5, 2, 2), 0.5),
            ("timedPred", (0, 1, 0), 8),
        ):
            with self.subTest(field=field, index=index):
                args = fixture()
                args[0][field][index] = value
                with self.assertRaises(ValueError):
                    cost.summarize(*args)

    def test_paths_with_distinct_extras_can_have_different_costs(self):
        raw, target, parity = fixture()
        raw["timedMask"][7, 1, :4] = [False, False, True, True]
        raw["forwards"][7] = [2, 3, 3, 3]
        raw["tokenCount"][7] = [80, 81, 129, 129]
        out = cost.recount(raw, target, parity)
        np.testing.assert_array_equal(out["forwards"], [64, 65, 65, 65])
        np.testing.assert_array_equal(out["tokenCount"], [5280, 5281, 8449, 8449])
