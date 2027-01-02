"""No registered seeds, text, or checkpoint required."""

import json
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_step43_study as study


@unittest.skipIf(torch is None, "requires torch")
class TestStudy(unittest.TestCase):
    def test_independent_audit_and_corruption(self):
        for dtype in ("float32", "float64"):
            trial = study.sample(getattr(torch, dtype), 8643)
            data = {k: v[None] for k, v in trial.items()}
            report = study.verify(data, dtype, [8643])
            self.assertTrue(all(report["exact"].values()))
            self.assertEqual(
                report["valid"], max(report["scaled"].values()) <= study.EPS[dtype]
            )
            self.assertTrue(report["anchored"]["valid"], report["anchored"])
            if not report["valid"]:
                self.assertIn("8643", report["failedSeeds"])
                self.assertFalse(report["candidate"])
            if dtype == "float64":
                self.assertTrue(report["valid"])
            self.assertTrue(report["sameEarly"])
            self.assertTrue(report["reuseExplainsGap"])
            json.dumps(report, allow_nan=False)
            trial["projections"][1] += 1
            trial["bits"][-1, 1] ^= True
            trial["tail"][0, 0] += 1
            flags, errors = study.verify_one(trial, getattr(torch, dtype), 8643)
            self.assertFalse(flags["reapplied"])
            self.assertFalse(flags["bits"])
            self.assertFalse(flags["cost"])
            self.assertGreater(errors["tail"], 1e-3)

    def test_only_eligible_rows_may_vote(self):
        scores = np.array([0.25, -0.1, 0.01, -0.4, 0.25, 0, 0.24, -0.24])
        raw = np.array([0.25, -0.25, 0.24, 1.0])
        allowed = np.array([True, True, True, False, True, True, True, True])
        vote, strong, sent, pending = study._route(scores, raw, allowed)
        self.assertEqual(np.where(strong)[0].tolist(), [0, 4])
        self.assertEqual(np.where(sent)[0].tolist(), [1])
        self.assertFalse(vote[1])
        self.assertEqual(np.where(pending)[0].tolist(), [2, 5, 6, 7])
