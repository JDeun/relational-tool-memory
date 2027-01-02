"""Independent retrieval test. No target calls or held-out observations."""

import unittest

import numpy as np
import rtm_carry_online_current_recall_trial as trial


class IndependentRecall(unittest.TestCase):
    def test_joint_decision(self):
        v = {
            "all": {"n": 32, "bounds": [0.01, 0.02], "mean": 0.015},
            "matchedReturn": {"n": 12, "bounds": [0, 0.01], "mean": 0.005},
        }
        row = {
            "fourth": {"specific": True, "gains": {"updated": v}},
            "alarm": {"specific": False, "updateOverReceipt": v},
        }
        r = trial.decide({"usual": row, "shifted": row})
        self.assertTrue(r["fourthOverUpdated"])
        self.assertFalse(r["alarmUpdatedOverReceipt"])
        v["matchedReturn"]["n"] = 0
        self.assertIsNone(
            trial.decide({"usual": row, "shifted": row})["alarmUpdatedOverReceipt"]
        )

    def test_shared_choice(self):
        n = 256
        rng = np.random.default_rng(2394)
        base = np.full((n, 9, 64), 0.4)
        steps = np.tile(np.arange(0, 64, 8), (n, 1))
        flips = np.tile(np.arange(9), (n, 1))
        x = np.zeros((n, 9, 4, 2, 8))
        grid = np.zeros((n, 9, 4, 4, 4))
        raw = np.zeros((5, n, 9, 4))
        branches = np.broadcast_to(
            np.linspace(0.1, 0.8, 8)[None, None, :, None], (n, 9, 8, 64)
        )
        doc = trial.frozen.forecasts(grid, x, base, branches, steps, flips, raw, 0.1)
        self.assertTrue((doc["stop"] == 3).all())
        j = trial.NAMES.index("internal")
        np.testing.assert_array_equal(doc["choices"][:, j], 3)
        np.testing.assert_array_equal(doc["forecast"][:, j, ..., :26], 0.4)
        phase = np.tile(np.arange(64) % 5, (128, 1))
        mark = np.ones(128, bool)
        trial.frozen.ablate(
            doc,
            {
                "steps": steps,
                "flips": flips,
                "base": base,
                "verified": branches,
                "grid": grid,
            },
            raw[0],
        )
        np.testing.assert_array_equal(doc["compact"], doc["forecast"][:, j])
        v = trial.evaluate(
            doc,
            slice(128, 256),
            rng.integers(0, 2, (128, 64)),
            phase,
            mark,
            mark,
            239702,
        )
        self.assertFalse(v["alarm"]["specific"])
        self.assertEqual(v["fourth"]["gains"]["updated"]["all"]["mean"], 0)

    def test_protection(self):
        row = {
            "updated": {
                "changed": 0.01,
                **{k: {"bounds": [1e-5, 0.1], "n": 1} for k in trial.TARGETS},
            }
        }
        protect = {"change": {"mean": 0}}
        self.assertTrue(trial.gates(row, protect, "updated"))
        protect["change"]["mean"] = -1e-12
        self.assertFalse(trial.gates(row, protect, "updated"))
        protect["change"]["mean"] = None
        self.assertIsNone(trial.gates(row, protect, "updated"))
