"""Fabricated one-pass timings, answer pairs and shuffled scenario labels."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_field_cost import summarize


def _fixture():
    y = (np.arange(64).reshape(8, 8) % 3) == 0
    bits = np.tile(y, (8, 1, 1))
    bits[:, :3, 0] ^= True
    bits[1] = y
    bits[1, 6, 1] ^= True
    bits[4] = bits[6] = y
    pending = np.ones_like(bits)
    pending[1, 2, :3] = False
    times = np.full((8, 8), 10**9 * 10, np.int64)
    times[1] = np.arange(1, 9) * 10**9
    times[[2, 3, 4, 6]] = 1
    baseline = np.full((8, 8), 100, np.int64)
    peak = baseline + 50
    peak[1] = 120
    peak[[2, 3, 4, 6]] = 100
    z = {
        "bits": bits,
        "pending": pending,
        "ns": times,
        "baseline": baseline,
        "peak": peak,
    }
    return (
        z,
        y,
        np.arange(32, dtype=np.int64).reshape(8, 4),
        {"outside": bits[0].copy()},
    )


class FieldCostTest(unittest.TestCase):
    def test_hits_resources_and_diagnostic_exclusion(self):
        result = summarize(*_fixture())
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["passed"])
        self.assertEqual(result["timedDirect"], [0, 5, 7])
        self.assertEqual(result["direct"], ["base", "virtual", "joint", "outside"])
        ours = result["scores"]["write"]
        self.assertEqual(ours["hits"], 63)
        self.assertEqual(ours["both"], 31)
        self.assertEqual(ours["scenarioHits"], [8, 8, 8, 8, 8, 8, 7, 8])
        self.assertEqual(ours["exitsByBatch"], [0, 0, 3, 0, 0, 0, 0, 0])
        self.assertEqual(ours["exitHits"], 3)
        self.assertEqual(ours["totalNs"], 36 * 10**9)
        self.assertEqual(ours["medianSeconds"], 4.5)
        self.assertEqual(ours["p95Seconds"], 7.65)
        self.assertEqual(ours["perCorrect"], 36 / 63)
        self.assertEqual(ours["peakBytes"], 120)
        self.assertEqual(ours["extraBytes"], 20)
        for key in result["direct"]:
            row = result["scores"][key]
            self.assertEqual(row["candidateFixes"], 3)
            self.assertEqual(row["candidateLosses"], 1)
            self.assertEqual(row["hits"], 61)
            self.assertEqual(row["both"], 29)
        self.assertNotIn("totalNs", result["scores"]["outside"])
        self.assertEqual(result["leaveOneOut"], [1, 1, 1, 2, 2, 2, 3, 2])

    def test_reselect_untimed_after_omitting_scenario(self):
        z, y, layout, extra = _fixture()
        extra["hidden"] = y.copy()
        extra["hidden"][4, :4] ^= True
        r = summarize(z, y, layout, extra)
        self.assertTrue(r["accuracy"])
        self.assertFalse(r["robust"])
        self.assertFalse(r["passed"])
        self.assertEqual(r["bestDirectAfterOmission"][4], ["hidden"])
        self.assertEqual(r["leaveOneOut"][4], -1)

    def test_omissions_follow_pairs_not_batches(self):
        z, y, layout, extra = _fixture()
        layout[1, 0], layout[0, 1] = 1, 4
        r = summarize(z, y, layout, extra)
        self.assertTrue(r["accuracy"])
        self.assertEqual(r["scores"]["base"]["scenarioHits"][:2], [6, 8])
        self.assertEqual(r["leaveOneOut"][0], 0)
        self.assertFalse(r["robust"])

    def test_full_gate_includes_reverse_erase_and_extra(self):
        for j in (2, 3, None):
            z, y, layout, extra = _fixture()
            if j is None:
                extra["outside"] = z["bits"][1].copy()
            else:
                z["bits"][j] = z["bits"][1]
            result = summarize(z, y, layout, extra)
            self.assertFalse(result["accuracy"])
            self.assertFalse(result["passed"])
            self.assertEqual(result["robust"], j is not None)

    def test_resource_ties_and_matched_baseline(self):
        for j in (0, 5, 7):
            for key in ("time", "extra", "peak"):
                z, y, layout, extra = _fixture()
                if key == "time":
                    z["ns"][j] = z["ns"][1, ::-1]
                elif key == "peak":
                    z["peak"][j] = 120
                    z["baseline"][j] = 80
                else:
                    z["baseline"][j] = 130
                r = summarize(z, y, layout, extra)
                self.assertFalse(r[key])
                self.assertFalse(r["passed"])
                for other in {"time", "peak", "extra"} - {key}:
                    self.assertTrue(r[other])
        z, y, layout, extra = _fixture()
        z["baseline"][1, 0] = 50
        z["peak"][1, 0] = 110
        r = summarize(z, y, layout, extra)
        self.assertEqual(r["scores"]["write"]["extraBytes"], 60)
        self.assertFalse(r["extra"])

    def test_overflow_and_zero_correct(self):
        z, y, layout, extra = _fixture()
        z["ns"][5] = np.iinfo(np.int64).max
        z["bits"][5] = ~y
        result = summarize(z, y, layout, extra)
        self.assertTrue(result["time"])
        self.assertEqual(result["scores"]["virtual"]["totalNs"], 8 * (2**63 - 1))
        self.assertIsNone(result["scores"]["virtual"]["perCorrect"])
        json.dumps(result, allow_nan=False)

    def test_malformed(self):
        z, y, layout, extra = _fixture()
        for name, value in z.items():
            with self.assertRaises(ValueError):
                summarize({**z, name: value[:-1]}, y, layout, extra)
        for wrong in ({}, {"write": y}, {"outside": y.astype(int)}):
            with self.assertRaises(ValueError):
                summarize(z, y, layout, wrong)
        with self.assertRaises(ValueError):
            summarize(z, y, layout % 31, extra)
        z["peak"][7, 7] = 1
        with self.assertRaises(ValueError):
            summarize(z, y, layout, extra)


if __name__ == "__main__":
    unittest.main()
