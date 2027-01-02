import unittest

import numpy as np
import rtm_qos_score as q


class ScoreTests(unittest.TestCase):
    def test_denominator(self):
        answers = np.array(
            [
                [3.0, 2, 3, 4],
                [1, 2, 0, 6],
                [5, 5, 8, 9],
                [1, 2, np.nan, 4],
                [1, 1, 0, 0],
            ]
        )
        ok, missing, tied = q.valid(answers)
        self.assertEqual(ok.tolist(), [True, False, False, False, False])
        self.assertEqual((missing, tied), (3, 1))
        a = q.summary(np.zeros((1, 4)), answers[ok])
        self.assertEqual((a["first"], a["second"], a["both"], a["ties"]), (0, 1, 0, 2))
        self.assertEqual(a["mae_seconds"], 2.0)
        with self.assertRaises(ValueError):
            q.summary(answers[:0], answers[:0])

    def test_clusters(self):
        a = np.array([[1, 1, 1], [1, 1, 1], [0, 1, 0], [1, 1, 1]], bool)
        b = ~a
        report = q.compare({"a": a, "b": b}, "a", "b", [6, 6, 7, 7], [1, 2, 2, 1])
        self.assertEqual(
            report["both"],
            {"gap": 2, "gain": 3, "loss": 1, "leave_site_min": 0, "leave_time_min": 0},
        )
        self.assertFalse(q.eligibility([report]))
        self.assertTrue(
            q.eligibility(
                [
                    q.compare(
                        {"a": np.ones_like(a), "b": np.zeros_like(a)},
                        "a",
                        "b",
                        [0, 1, 1, 1],
                        [1, 1, 1, 2],
                    )
                ]
            )
        )

    def test_report(self):
        n = 8
        y = np.tile([1.0, 2, 3, 4], (n, 1))
        z = np.log(y)
        data = {
            "targets": y,
            "site": np.arange(n),
            "time": np.arange(n),
            "near": np.arange(n) < 4,
        }
        ii = np.tile([0, 1], (n, 1))
        r = {
            "bad": -z,
            "audited": z,
            "restored": z,
            "restored_all": np.ones(n, bool),
            "counts": [0, n],
            "trust": np.arange(n) / n,
            "hit": np.ones(n, bool),
            "switch": np.zeros(n, bool),
            "drift": np.arange(n) / n,
            "outside_pick": ii,
        }
        for s in q.SCOPES:
            for m in q.METHODS:
                r[s + "_" + m] = (
                    z
                    if s == "learned"
                    or (s == "direct" and m in ("inside", "reference"))
                    else -z
                )
            r[s + "_pick"] = ii
            r[s + "_obs"] = np.ones((n, 2))
        report = q.grade(data, r, 0, "example")
        self.assertEqual(
            report["gates"],
            {
                "prediction": True,
                "selection": False,
                "reference": True,
                "corrected": True,
                "restoration": True,
            },
        )
        self.assertEqual(report["strata"]["change"]["n"], 3)
        self.assertGreater(report["trust_change_minus_stable"], 0)
        r["direct_unsplit"] = z
        r["learned_reference"] = -z
        r["drift"] *= 0
        report = q.grade(data, r, 0, "example")
        self.assertFalse(report["gates"]["prediction"])
        self.assertFalse(report["gates"]["reference"])
        self.assertIsNone(report["trust_change_minus_stable"])
