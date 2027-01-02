import unittest
from datetime import datetime, timezone

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_train as m


def stamp(d):
    return (
        datetime.fromtimestamp(10000000 + d, timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


def row(n, t, d=3):
    return {
        "id": n,
        "head_sha": f"{n:040x}",
        "created_at": stamp(t),
        "updated_at": stamp(t + d),
        "status": "completed",
        "conclusion": "success",
        "run_attempt": 1,
        "event": "push",
    }


class TestCITimeline(unittest.TestCase):
    def test_strict_availability(self):
        seq = [row(i, i * 10) for i in range(1, 6)] + [
            row(6, 55, 5),
            row(7, 60, 70),
            row(8, 60),
        ]
        data, drop = m.construct(seq, [], set(), 10000099)
        np.testing.assert_array_equal(data["ids"], [5, 6, 8])
        np.testing.assert_array_equal(data["origin"][-1], [5, 4, 3, 2])
        np.testing.assert_array_equal(data["requests"][-1], [6, 5, 4])
        self.assertEqual(drop, {"insufficientHistory": 4, "afterCutoff": 1})

    def test_current_and_future_invariance(self):
        seq = [row(i, i * 10) for i in range(1, 10)]
        data, _ = m.construct(seq, [], set(), 10000999)
        seq[4]["updated_at"] = stamp(800)
        seq[5]["event"] = "pull_request"
        alt, _ = m.construct(seq, [], set(), 10000999)
        np.testing.assert_array_equal(data["observations"][0], alt["observations"][0])
        self.assertNotEqual(data["duration"][0], alt["duration"][0])

    def test_duplicate_and_retry(self):
        seq = [row(i, i * 10) for i in range(1, 10)]
        seq[4]["run_attempt"] = 2
        seq[5]["head_sha"] = seq[2]["head_sha"]
        seq[6]["conclusion"] = "cancelled"
        d, drop = m.construct(seq[3:], seq[:3], {seq[7]["head_sha"]}, 10000999)
        np.testing.assert_array_equal(d["origin"], [[8, 6, 4, 2]])
        self.assertEqual(drop["duplicate"], 2)

    def test_limits(self):
        np.testing.assert_array_equal(
            m.encode([1, 2, 3, 4, 5], [2, 4]), [0, 0, 1, 1, 2]
        )
        with self.assertRaises(ValueError):
            m.scale(np.zeros((3, 15)), np.zeros(12), np.ones(12))
