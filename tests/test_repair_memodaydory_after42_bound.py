"""Invented evidence, small integer timings and physical batch interventions."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_after42_bound import analyze


def _fixture():
    y = np.ones((8, 8), bool)
    bits = np.ones((19, 8, 8), bool)
    bits[:, 0, 0] = False
    bits[:, 1, 0] = False
    strong = np.ones_like(bits)
    strong[:, 0:3, :2] = False
    strong[17] = False
    amp = np.zeros_like(bits, dtype=np.float32)
    amp[:, :2, :2] = 1
    ns = np.full((3, 19, 8), 20, np.int64)
    ns[:, 11] = 10
    baseline = np.full_like(ns, 100)
    peak = baseline + 30
    peak[:, 11] = 120
    raw = {
        "bits": bits,
        "strong": strong,
        "sent": np.zeros_like(bits),
        "amplitude": amp,
        "ns": ns,
        "peak": peak,
        "baseline": baseline,
    }
    return raw, y, np.arange(32, dtype=np.int64).reshape(8, 4)


class After42Test(unittest.TestCase):
    def test_oracle_and_shared_tail_are_different_claims(self):
        result = analyze(*_fixture())
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["correctableErrors"], 2)
        self.assertEqual(result["activePendingRows"], 4)
        self.assertEqual(result["activePendingAccuracy"], 0.5)
        for name, count in (("activePending", 1), ("pending", 2), ("unrestricted", 64)):
            f = result["families"][name]
            self.assertEqual(f["jointPassMasks"], count)
            self.assertEqual(f["minimumBatches"], 2)
            self.assertEqual(f["minimumMasks"], [3])
            self.assertEqual(f["requiredBatches"], [0, 1])
            self.assertEqual(
                f["allAllowed"]["leaveOneOutVsBestDirect"], [1, 1, 2, 2, 2, 2, 2, 2]
            )
        # The oracle can fix a pending answer against frozen 17. A common
        # continuation cannot improve the gap between 11 and 17 on that row.
        self.assertFalse(result["matched"]["17"]["fixedEarlyStrictWinWithSharedTail"])
        self.assertFalse(result["matched"]["12"]["strictOmissionWinRuledOut"])

    def test_scenarios_are_not_physical_batches(self):
        raw, y, layout = _fixture()
        layout[0, 1], layout[1, 0] = 4, 1
        r = analyze(raw, y, layout)
        family = r["families"]["unrestricted"]
        self.assertTrue(family["ruledOut"])
        self.assertIsNone(family["minimumBatches"])
        self.assertIsNone(family["requiredBatches"])
        self.assertEqual(family["allAllowed"]["maxHits"], 64)
        self.assertEqual(family["allAllowed"]["leaveOneOutVsBestDirect"][0], 0)
        self.assertTrue(r["matched"]["13"]["strictOmissionWinRuledOut"])

    def test_zero_active_and_early_disagreement(self):
        raw, y, l = _fixture()
        raw["amplitude"][11] = 0
        raw["bits"][12, 6, 2] = False
        raw["bits"][17, 6, 2] = False
        raw["bits"][17, 2, 0] = False
        result = analyze(raw, y, l)
        self.assertIsNone(result["activePendingAccuracy"])
        self.assertEqual(result["families"]["activePending"]["masks"], 1)
        self.assertEqual(
            result["families"]["unrestricted"]["allAllowed"]["maxHits"], 62
        )
        self.assertEqual(result["matched"]["12"]["outsideDisagreements"], [[6, 2]])
        self.assertEqual(result["matched"]["17"]["outsideDisagreements"], [[2, 0]])
        self.assertEqual(result["matched"]["17"]["fixedEarlyGapWithSharedTail"], 1)
        raw["strong"][11] = True
        raw["amplitude"][11] = 1
        r = analyze(raw, y, l)
        self.assertEqual(r["pendingRows"], 0)
        self.assertEqual(r["correctableErrors"], 0)

    def test_necessary_batch_shared_across_repetitions(self):
        raw, y, l = _fixture()
        # Each tie occurs in a different run. No single repetition alone
        # requires both the extra eligible batch 2 and the early-only batch 7.
        raw["peak"][0, 11, 2] = 130
        raw["peak"][2, 11, 7] = 130
        r = analyze(raw, y, l)["families"]
        self.assertTrue(r["activePending"]["ruledOut"])
        self.assertTrue(r["pending"]["ruledOut"])
        self.assertEqual(r["pending"]["allAllowed"]["failedRepeats"]["peakBytes"], [2])
        self.assertEqual(r["unrestricted"]["requiredBatches"], [0, 1, 2, 7])
        self.assertEqual(r["unrestricted"]["minimumMasks"], [135])

    def test_baseline_is_a_floor_and_extra_is_matched(self):
        raw, y, l = _fixture()
        # A selected child cannot go below starting RSS, including at equality.
        raw["baseline"][1, 11, 7] = 130
        raw["peak"][1, 11, 7] = 150
        raw["peak"][1, 14, 1] = 151
        raw["baseline"][1, 14, 1] = 150
        r = analyze(raw, y, l)
        self.assertEqual(r["strictResourceLimits"]["extraBytes"][1], 30)
        f = r["families"]["unrestricted"]
        self.assertTrue(f["ruledOut"])
        self.assertEqual(f["allAllowed"]["failedRepeats"]["peakBytes"], [1])
        self.assertEqual(f["allAllowed"]["floors"]["extraBytes"], [0, 0, 0])

    def test_time_and_extra_ties_and_overflow(self):
        raw, y, l = _fixture()
        raw["ns"][0, 0] = np.iinfo(np.int64).max
        raw["ns"][1, 13] = 1
        raw["peak"][2, 12] = raw["baseline"][2, 12]
        r = analyze(raw, y, l)
        self.assertEqual(r["strictResourceLimits"]["timeNs"], [160, 8, 160])
        f = r["families"]["unrestricted"]["allAllowed"]["failedRepeats"]
        self.assertEqual(f["timeNs"], [1])
        self.assertEqual(f["extraBytes"], [2])

    def test_invalid(self):
        for name in ("bits", "strong", "sent", "amplitude", "ns", "peak", "baseline"):
            raw, y, l = _fixture()
            raw[name] = raw[name].astype(float)
            with self.assertRaises(ValueError):
                analyze(raw, y, l)
        raw, y, l = _fixture()
        l[0] = 1
        with self.assertRaises(ValueError):
            analyze(raw, y, l)
        raw, y, l = _fixture()
        raw["peak"][1, 11, 6] = 1
        with self.assertRaises(ValueError):
            analyze(raw, y, l)


if __name__ == "__main__":
    unittest.main()
