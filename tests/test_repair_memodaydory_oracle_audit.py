"""Use only fabricated decisions for the post-score oracle checks."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_field_cost import summarize
from rtm_repair_memodaydory_oracle_audit import analyze, report


class OracleAuditTests(unittest.TestCase):
    def setUp(self):
        self.layout = np.arange(32).reshape(4, 8).T.copy()
        self.y = np.ones((8, 8), dtype=bool)
        self.z = {
            "bits": np.ones((8, 8, 8), dtype=bool),
            "amplitude": np.ones((8, 8, 8)),
            "pending": np.ones((8, 8, 8), dtype=bool),
            **{k: np.ones((8, 8), dtype=np.int64) for k in ("ns", "baseline", "peak")},
        }
        self.z["bits"][[0, 5, 7], :, ::2] = False
        self.z["bits"][1, :, 1::2] = False
        self.z["pending"][1] = False
        self.extra = {"untimed": self.z["bits"][0].copy()}

    def run_audit(self):
        metrics = summarize(self.z, self.y, self.layout, self.extra)
        analysis = analyze(self.z, self.y, self.layout, metrics)
        json.dumps(analysis, allow_nan=False)
        return analysis

    def test_pair_requires_common_action(self):
        result = self.run_audit()
        menus = result["menus"]
        self.assertEqual(result["fixedWriteHits"], 32)
        pair = menus["pairIgnoreWrite"]
        self.assertEqual(pair["bestHits"], 32)
        self.assertFalse(pair["possible"])
        row = menus["rowIgnoreWrite"]
        self.assertEqual(row["bestHits"], 64)
        self.assertEqual(row["minimumPendingForWin"], 2)
        self.assertEqual(row["netGainOverFixedWrite"], 32)
        self.assertTrue(row["possibleWithFewerPending"])
        self.assertEqual(menus["pairIgnoreWriteReverse"]["bestHits"], 64)
        self.assertEqual(menus["pairIgnoreWriteReverse"]["minimumPendingForWin"], 4)

    def test_zero_amplitude_stays_at_base(self):
        self.z["amplitude"][:] = 0
        result = self.run_audit()
        self.assertEqual(
            result["inactiveDiscrepanciesByAction"],
            {
                "bits": [0, 64, 32],
                "pending": [0, 64, 0],
            },
        )
        for answer in result["menus"].values():
            self.assertEqual(answer["minimumPending"], 64)
            self.assertEqual(answer["minimumErrors"], 32)
            self.assertIsNone(answer["minimumPendingForWin"])

    def test_wins_concentrated_in_one_scenario(self):
        # Physical rows (4..7, 0..1) belong to scenario 1 across four batches.
        self.z["amplitude"][:] = 0
        self.z["amplitude"][:, 4:, :2] = 1
        menu = self.run_audit()["menus"]["pairIgnoreWriteReverse"]
        self.assertEqual(menu["bestHits"], 36)
        self.assertEqual(menu["bestOmissionGaps"], [4, 0, 4, 4, 4, 4, 4, 4])
        self.assertFalse(menu["possible"])

    def test_strongest_control_per_omission_and_strict_pending(self):
        self.extra["untimed"] = self.y.copy()
        self.extra["untimed"][4:, :2] = False
        self.extra["other"] = self.y.copy()
        self.extra["other"][:4, :2] = False
        result = self.run_audit()
        self.assertEqual(
            result["directHitsAfterOmission"], [56, 56, 48, 48, 48, 48, 48, 48]
        )
        self.assertFalse(result["menus"]["rowIgnoreWrite"]["possible"])
        self.extra = {"untimed": self.z["bits"][0]}
        self.z["pending"][7] = False
        self.z["pending"][7, 0, :2] = True
        menu = self.run_audit()["menus"]["rowIgnoreWrite"]
        self.assertTrue(menu["possible"])
        self.assertFalse(menu["possibleWithFewerPending"])

    def test_requires_all_primary_receipts_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("children", "checks", "scores"):
                with self.assertRaises(FileNotFoundError):
                    report(folder, "sealed")
                path = folder / (name + ".json")
                path.write_text('{"seal":"different"}')
                with self.assertRaisesRegex(ValueError, "Unexpected receipt"):
                    report(folder, "sealed")
                path.write_text('{"seal":"sealed"}')


if __name__ == "__main__":
    unittest.main()
