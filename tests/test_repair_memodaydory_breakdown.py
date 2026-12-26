"""Synthetic timing, accuracy and memory comparisons with exact boundaries."""

import unittest

import numpy as np
from rtm_repair_memodaydory_breakdown import compare, summarize


class CostBreakdown(unittest.TestCase):
    def test_ratios_ceilings_and_independent_cuts(self):
        result = compare(21, 8, 250, 20, 10, 200)
        self.assertEqual(result["timeRatio"], 1.05)
        self.assertEqual(result["inverseHits"], 1.25)
        self.assertAlmostEqual(result["costRatio"], 1.3125)
        self.assertEqual(result["peakRatio"], 1.25)
        self.assertEqual(result["needEqual"], 11)
        self.assertEqual(result["need105"], 10)
        self.assertAlmostEqual(result["timeCut105"], 0.2)
        self.assertAlmostEqual(result["peakCut105"], 0.16)
        self.assertFalse(result["pass"])
        # Extra hits can offset a slower candidate, but not excess memory.
        fast = compare(24, 12, 210, 20, 10, 200)
        self.assertEqual(fast["costRatio"], 1)
        self.assertEqual(fast["timeCut105"], 0)
        self.assertEqual(fast["peakCut105"], 0)
        self.assertTrue(fast["pass"])
        self.assertFalse(compare(24, 12, 211, 20, 10, 200)["pass"])

    def test_exact_five_percent_boundary(self):
        # At this size, a single extra ns or byte is lost in float64 ratios.
        unit = 2**50
        t = 21 * unit
        u = 20 * unit
        for time, peak, passes, needed in (
            (t, t, True, 10),
            (t + 1, t, False, 11),
            (t, t + 1, False, 10),
        ):
            result = compare(time, 10, peak, u, 10, u)
            self.assertIs(result["pass"], passes)
            self.assertEqual(result["need105"], needed)
            self.assertEqual(result["timeCut105"] > 0, time > t)
            self.assertEqual(result["peakCut105"] > 0, peak > t)

    def test_undefined_per_hit_cost(self):
        for n, k in ((0, 10), (8, 0), (0, 0)):
            result = compare(21, n, 250, 20, k, 200)
            for key in ("costRatio", "inverseHits", "timeCut105"):
                self.assertIsNone(result[key])
            self.assertFalse(result["pass"])
            self.assertEqual(result["timeRatio"], 1.05)
            self.assertEqual(result["peakRatio"], 1.25)
            self.assertAlmostEqual(result["peakCut105"], 0.16)
            if k:
                self.assertEqual(result["needEqual"], 11)
                self.assertEqual(result["need105"], 10)
            else:
                self.assertIsNone(result["needEqual"])
                self.assertIsNone(result["need105"])

    def test_invalid_counts_or_units(self):
        for idx, bad in enumerate((0, -1, 0, 0, -1, 0)):
            args = [10, 4, 20, 10, 4, 20]
            args[idx] = bad
            with self.assertRaises(ValueError):
                compare(*args)


class PathSelection(unittest.TestCase):
    def setUp(self):
        self.hits = np.full((9, 8), 5, np.int64)
        self.hits[3, :2] = [4, 6]
        self.hits[8] = 4
        self.ns = np.full_like(self.hits, 10)
        self.ns[1] = 12
        self.ns[[0, 4], -1] = 16
        self.ns[5, -1] = 15
        self.ns[6] = [8] * 7 + [18]
        self.peak = np.full_like(self.hits, 100)
        self.peak[[0, 4, 5], -1] = 140
        self.peak[7, -1] = 141
        self.direct = (3, 2, 1)

    def report(self):
        return summarize(self.hits, self.ns, self.peak, 4, self.direct)

    def compare_rows(self, reference, omit=-1):
        use = np.arange(8) != omit

        def values(i):
            return (
                int(self.ns[i, use].sum()),
                int(self.hits[i, use].sum()),
                int(self.peak[i, use].max()),
            )

        return compare(*values(4), *values(reference))

    def test_tie_break_and_reselection(self):
        report = self.report()
        # All three have 40 hits. Path 1 is slower and paths 2,3 tie on time.
        self.assertEqual(report["bestDirect"], 2)
        for key, reference in (("full", 2), ("base", 0)):
            for field, value in self.compare_rows(reference).items():
                self.assertEqual(report[key][field], value)
        for kind in ("fixed", "reselected"):
            records = report[kind]
            self.assertEqual(len(records), 8)
            for omit, record in enumerate(records):
                expected = 3 if kind == "reselected" and omit == 0 else 2
                self.assertEqual(record["reference"], expected)
                for field, value in self.compare_rows(expected, omit).items():
                    self.assertEqual(record[field], value)
            self.assertEqual([i for i, r in enumerate(records) if r["pass"]], [7])

    def test_p95_and_strict_dominance(self):
        report = self.report()
        # Base exactly ties. Path 6 is faster overall, but p95 is 14.5 vs
        # 13.9. Path 7 uses one extra byte. Path 8 has fewer hits.
        self.assertEqual(report["dominators"], [2, 3, 5])
        self.assertEqual(report["controlDominators"], [2, 3])
        # Moving a single ns off the tail drops the p95 to 13.85.
        self.ns[6, -1] -= 1
        self.assertEqual(self.report()["dominators"], [2, 3, 5, 6])
        self.hits[0, 1] += 1
        self.assertEqual(self.report()["controlDominators"], [0, 2, 3])

    def test_zero_after_removing_only_correct_batch(self):
        self.hits[4] = 0
        self.hits[4, 2] = 1
        report = self.report()
        for key in ("fixed", "reselected"):
            self.assertIsNone(report[key][2]["costRatio"])
            self.assertFalse(report[key][2]["pass"])
            self.assertIsNotNone(report[key][3]["costRatio"])

    def test_invalid_panel(self):
        h, t, m = self.hits, self.ns, self.peak
        for args in (
            (h[:, :7], t, m, 4, self.direct),
            (h, t[:-1], m, 4, self.direct),
            (h, t, m, 0, self.direct),
            (h, t, m, 2, self.direct),
            (h, t, m, 4, ()),
            (h + 9, t, m, 4, self.direct),
            (h, t * 0, m, 4, self.direct),
        ):
            with self.assertRaises(ValueError):
                summarize(*args)
