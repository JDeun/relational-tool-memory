"""Small fabricated traces for the pre-entry memory ceiling."""

import json
import math
import unittest

import numpy as np
from rtm_repair_memodaydory_entry_bound import summarize


def _case(name="float32"):
    masks = np.array([[bool(m & (1 << i)) for i in range(8)] for m in range(256)])
    keep = np.stack((masks, masks))
    h = np.ones((2, 256, 8, 8), name)
    g = h.copy()
    g[1, :, 2, 3] = 2.0
    amp = np.zeros((2, 256, 8))
    amp[:, :, 2] = 0.01
    calls = np.full((2, 256, 52), 8, np.int64)
    calls[:, :, 12:] = keep.sum(axis=-1, keepdims=True)
    tail = np.where(keep, np.arange(1, 9, dtype=float), 0.0)
    tail[1, :, 2] *= -1  # Retained rows match their own path, not its comparator.
    prefix = np.full((2, 256), 100, np.int64)
    suffix = np.full_like(prefix, 85)
    suffix[:, -1] = 120
    return {
        "h": h,
        "g": g,
        "keep": keep,
        "amp": amp,
        "calls": calls,
        "tail": tail,
        "prefix": prefix,
        "suffix": suffix,
        "peak": np.maximum(prefix, suffix),
    }


class EntryBoundTest(unittest.TestCase):
    def test_all_combinations_and_full_comparison(self):
        for name in ("float32", "float64"):
            report = summarize(_case(name), name)
            self.assertTrue(report["passed"])
            self.assertEqual(report["changedRows"], [2])
            self.assertEqual(report["signed"]["marginComparisons"], 1016)
            self.assertEqual(report["sameMask"]["equal"], 256)
            self.assertEqual(
                report["direct"]["totalRowLayers"], 256 * 12 * 8 + 40 * 1024
            )
            self.assertEqual(len(report["byKept"]), 9)
            for n, row in enumerate(report["byKept"]):
                self.assertEqual(row["masks"], math.comb(8, n))
                self.assertEqual(row["allSigned"]["pairs"], math.comb(8, n) * 256)
                self.assertEqual(row["allSigned"]["signedLower"], 255 if n == 8 else 0)
                self.assertEqual(
                    row["allSigned"]["maximumSavingsBytes"], 20 if n == 8 else 0
                )
            json.dumps(report, allow_nan=False)

    def test_one_counterexample_and_independent_pair_counts(self):
        z = _case()
        z["suffix"][1, 1] = z["peak"][1, 1] = 105
        z["suffix"][0, 2] = z["peak"][0, 2] = 112
        out = summarize(z, "float32")
        self.assertFalse(out["passed"])
        self.assertFalse(out["checks"]["everyProperSubsetAtPrefix"])
        self.assertEqual(out["sameMask"]["signedLower"], 1)
        self.assertEqual(out["sameMask"]["signedHigher"], 1)
        self.assertEqual(out["sameMask"]["maximumSavingsBytes"], 12)
        for row in out["byKept"]:
            savings = [
                int(z["peak"][0, i]) - int(z["peak"][1, k])
                for i in range(256)
                if i.bit_count() == row["kept"]
                for k in range(256)
            ]
            self.assertEqual(
                row["allSigned"]["signedLower"], sum(t > 0 for t in savings)
            )
            self.assertEqual(
                row["allSigned"]["maximumSavingsBytes"], max(0, max(savings))
            )

    def test_reject_bad_masks_calls_and_readout(self):
        for field, index, value, key in (
            ("keep", (0, 128, 0), True, "rowOrder"),
            ("calls", (1, 0, 11), 0, "callsThrough11"),
            ("calls", (1, 0, 12), 8, "callsFrom12"),
            ("h", (0, 3, 0, 0), 2, "sourceMatches"),
            ("amp", (0, 15, 0), -0.0, "amplitudeMatches"),
            ("g", (0, 3, 1, 4), 2, "exitConstant"),
            ("tail", (0, 0, 1), 0.2, "zeroDroppedScores"),
            ("tail", (0, 2, 1), -2, "sameSigns"),
            ("tail", (0, 3, 0), 2, "withinTolerance"),
            ("prefix", (1, 255), 105, "commonPrefix"),
        ):
            z = _case()
            z[field][index] = value
            report = summarize(z, "float32")
            self.assertFalse(report["passed"])
            self.assertFalse(report["checks"][key])

    def test_scaled_tolerance_and_sign_are_separate(self):
        for name, limit in (("float32", 2e-5), ("float64", 1e-12)):
            z = _case(name)
            z["tail"][1, 128, 7] += limit * 8
            self.assertTrue(summarize(z, name)["passed"])
            z["tail"][1, 128, 7] += limit * 2
            self.assertFalse(summarize(z, name)["passed"])
            z["tail"][0, :, 0] *= limit / 4
            z["tail"][0, 1, 0] *= -1
            report = summarize(z, name)["direct"]
            self.assertEqual(report["signFailures"], 1)
            self.assertEqual(report["errorFailures"], 0)

    def test_data_integrity_before_comparison(self):
        for field, value in (
            ("amp", np.zeros((2, 256, 8), np.float32)),
            ("calls", np.zeros((2, 255, 52), np.int64)),
            ("tail", np.full((2, 256, 8), np.nan)),
            ("peak", np.zeros((2, 256), np.int64)),
        ):
            z = _case()
            z[field] = value
            with self.assertRaises(ValueError):
                summarize(z, "float32")
