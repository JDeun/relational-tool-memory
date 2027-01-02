import base64
import math
import struct
import unittest

import rtm_lib_grade as grade

KEYS = ["inside", "base"]


def event(ids, a=(512, 2, 1), b=(2, 512, 1)):
    encoded = {
        k: base64.b64encode(struct.pack(f"<{len(s)}H", *s)).decode("ascii")
        for k, s in zip(KEYS, (a, b), strict=True)
    }
    return {"n": max(1, len(ids)), "pos": ids, "ranks": encoded}


def trial(*projects):
    return {
        "cohort": "A",
        "controls": ["base"],
        "methods": KEYS,
        "projects": [
            {
                "ticks": len(events) + 1,
                "events": events,
                "alerts": dict.fromkeys(KEYS, 1),
                "false": dict.fromkeys(KEYS, 1),
            }
            for events in projects
        ],
    }


class GradeTests(unittest.TestCase):
    def test_midrank_excludes_all_positives(self):
        row = event([0, 1], (7, 7, 7, 10), (12, 9, 8, 9))
        self.assertEqual(grade._ranks(row, set(KEYS)), {"inside": 2.5, "base": 1})
        self.assertTrue(math.isinf(grade._ranks(event([]), set(KEYS))["inside"]))

    def test_project_omissions_and_oov(self):
        hit, unseen = event([0]), event([])
        result = grade.grade(trial([unseen, hit, hit], [hit, hit], [], [unseen]))
        self.assertTrue(result["pass"])
        self.assertEqual(result["pairs"], 2)
        score = result["methods"]["inside"]
        self.assertEqual(score["both"], 2)
        self.assertEqual(score["hit1"], 4)
        self.assertEqual(score["false"], 4)
        self.assertAlmostEqual(score["mrr"], 4 / 6)
        self.assertAlmostEqual(score["macro"], (2 / 3 + 1) / 3)
        self.assertEqual(score["known_mrr"], 1.0)
        self.assertEqual(result["comparisons"]["base"]["both"]["leave_min"], 1)
        self.assertEqual(result["diagnostics"]["at5"]["methods"]["base"]["both"], 2)
        self.assertAlmostEqual(
            result["diagnostics"]["macro"]["base"]["leave_min"], 1 / 6
        )

    def test_one_project_drives_advantage(self):
        hit = event([0])
        common = event([0, 1])
        score = grade.grade(trial([hit, hit], [common, common]))
        self.assertFalse(score["pass"])
        self.assertEqual(score["comparisons"]["base"]["both"]["leave_min"], 0)

    def test_invalid_payloads(self):
        for row in (event([0, 0]), event([3]), event([1], (1, 2))):
            with self.assertRaises(ValueError):
                grade._ranks(row, set(KEYS))
