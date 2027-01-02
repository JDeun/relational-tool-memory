"""Check stopping decisions and validation without real evaluation targets."""

import unittest
from copy import deepcopy

import numpy as np
import rtm_trust_reserve as study


class Reserve(unittest.TestCase):
    def test_stopping(self):
        row = {k: [0] * 7 for k in ("risk", "value", "conflict")}
        a = study.decision(row)
        for v in row.values():
            v.append(1)
        self.assertEqual(a, study.decision(row))
        self.assertEqual(a["conflict"], 7)
        row["risk"][2] = 0.25
        row["risk"][5] = 0.5
        row["conflict"][4:6] = [1, 1]
        row["value"][0] = 0.0005
        b = study.decision(row)
        self.assertEqual(
            [b[k] for k in ("value", "risk_10", "risk_25", "risk_50", "conflict")],
            [0, 2, 2, 5, 4],
        )

    def test_order_and_no_anticipation(self):
        row = {
            "steps": list(range(1, 9)),
            "replies": [0] * 7,
            "answers": [0] * 8,
            "pick": {"check": 2},
            "post": np.zeros((8, 64, 4, 2)),
            "prior": np.zeros((64, 4, 2)),
            "masks": np.ones((4, 8, 64), dtype=bool),
        }
        other = deepcopy(row)
        other["answers"][2] = 1
        other["post"][2, 3:] = 1
        study.verify(row, other)
        other["post"][2, 2] = 1
        with self.assertRaises(AssertionError):
            study.verify(row, other)
        other = deepcopy(row)
        other["pick"]["check"] = 7
        with self.assertRaises(AssertionError):
            study.verify(row, other)
