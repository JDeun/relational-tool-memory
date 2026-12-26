import unittest
from datetime import datetime, timedelta, timezone

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_holdout as h


def row(day, i, event="push"):
    base = datetime(2026, 12, day, tzinfo=timezone.utc) + timedelta(minutes=i)
    end = base + timedelta(seconds=5 + (i % 11))
    num = day * 1000 + i
    return {
        "id": num,
        "head_sha": f"{num:040x}",
        "event": event,
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
        "created_at": base.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updated_at": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


class TestHoldout(unittest.TestCase):
    def setUp(self):
        self.cal = [row(1, i) for i in range(50)]
        self.test = [row(4, i, "pull_request") for i in range(25)]

    def test_window_boundary_and_time(self):
        data, info = h.construct(self.cal + self.test, set())
        self.assertEqual(info["evaluation"]["kept"], 25)
        self.assertTrue(np.all(data["origin"][0] < 4000))
        amended = [dict(r) for r in self.test]
        amended[12]["updated_at"] = "2026-12-04T00:59:59Z"
        b, _ = h.construct(self.cal + amended, set())
        np.testing.assert_array_equal(data["x"][:13], b["x"][:13])
        np.testing.assert_array_equal(data["limits"], b["limits"])

    def test_exclusions_reconcile(self):
        self.test[0]["head_sha"] = self.cal[3]["head_sha"]
        self.test[1]["event"] = "schedule"
        self.test[2]["run_attempt"] = 2
        self.test[3]["conclusion"] = "cancelled"
        self.test[4]["updated_at"] = "2026-12-11T00:00:40Z"
        data, info = h.construct(self.cal + self.test, {self.test[5]["head_sha"]})
        self.assertEqual(len(data["ids"]), 19)
        self.assertEqual(
            info["evaluation"]["dropped"],
            {
                "duplicate": 2,
                "otherEvent": 1,
                "retry": 1,
                "status": 1,
                "afterCutoff": 1,
            },
        )
