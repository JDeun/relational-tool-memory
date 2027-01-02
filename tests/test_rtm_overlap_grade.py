import unittest

import rtm_overlap_grade as grader


def fixture():
    catalog = []
    for state in range(64):
        first, second = divmod(state % 4, 2)
        catalog.append(
            {
                "labels": [first, second],
                "hits": [first, second] + [0] * 5 + [second] + [0] * 6,
            }
        )
    weights = {str(i): [3 if j == i else 1 for j in range(64)] for i in range(16)}
    rows = {}
    for k in grader.METHODS:
        full = k in ("oracle", "fixed", "q06", "q17", "external06", "external17")
        path = []
        for old in range(16):
            for now, item in enumerate(catalog):
                first, second = item["labels"]
                path.append(
                    [
                        old,
                        now,
                        0,
                        first,
                        1 if full else 7,
                        second,
                        (now if full else old) % 4,
                    ]
                )
        rows[k] = path
    return catalog, {"mass": weights, "rows": rows, "checks": {"ok": True}}


class OverlapGradeTests(unittest.TestCase):
    def test_weighted_labels_and_blocks(self):
        catalog, panel = fixture()
        panel["rows"]["q06"].reverse()
        result = grader.grade(catalog, panel)
        self.assertEqual((result["mass"], result["rows"]), (1056, 1024))
        q = result["methods"]["q06"]
        self.assertEqual(
            (q["both"], q["plain"], q["same_receiver"]), (1056, 1024, 1056)
        )
        self.assertEqual(q["corrected"], 768)
        self.assertEqual(q["lost"], 0)
        self.assertEqual(q["vs"]["uniform"], {"gain": 768, "loss": 0})
        self.assertEqual(q["strata"]["unchanged"], {"mass": 48, "both": 48})
        self.assertEqual(sum(x["mass"] for x in q["strata"].values()), 1056)
        stale = result["methods"]["stale"]
        self.assertEqual(
            (stale["first"], stale["second"], stale["both"]), (544, 544, 288)
        )
        self.assertEqual(stale["same_receiver"], 0)
        self.assertEqual(
            result["comparisons"]["q06"]["program"]["both"],
            {"gap": 768, "leave_min": 720},
        )
        self.assertEqual(len(result["comparisons"]["q06"]), 9)
        self.assertEqual(result["pass"], {"q06": True, "q17": True})

    def test_detachment_is_a_transition(self):
        self.assertEqual(grader._stratum(63, 63), "unchanged")
        self.assertEqual(grader._stratum(7, 15), "changed")
        self.assertEqual(grader._stratum(7, 56), "detached")
        self.assertEqual(grader._stratum(56, 63), "detached")
        self.assertEqual(grader._stratum(63, 0), "changed")

    def test_single_prior_advantage(self):
        self.assertEqual(
            grader._contrast({4: 9, 17: 7}, {4: 8, 17: 7}), {"gap": 1, "leave_min": 0}
        )

    def test_corruption_is_rejected(self):
        catalog, panel = fixture()
        path = panel["rows"]["oracle"]
        saved = path[1].copy()
        for bad in (
            path[0],
            [0, 1, 0, 0, 0, 0, 1],
            [0, 1, 0, 1, 1, 1, 1],
            [0, 1, 0, 0, 1, 1, 3],
        ):
            path[1] = bad
            with self.assertRaises(ValueError):
                grader.grade(catalog, panel)
        path[1] = saved
        panel["mass"]["0"][1] = 0
        with self.assertRaises(ValueError):
            grader.grade(catalog, panel)
