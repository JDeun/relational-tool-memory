"""Synthetic action and pair labels for stream-level grading checks."""

import json
import unittest

from rtm_revive_grade import grade

N = 96 * 16


def fixture():
    return {
        "rows": 96,
        "ticks": 16,
        "pred": {"inside": [0] * N, "base": [17] * N, "blind": [0] * N},
        "actions": {"inside": [2] * N, "base": [3] * N, "blind": [-1] * N},
        "answers": [0] * N,
        "kind": ["stay", "return", "partial", "novel"] * (N // 4),
        "shift": [True, False] * (N // 2),
        "past": [[17, 82, 0, 0] for _ in range(N)],
        "controls": ["base"],
        "unused": "ignore",
    }


class GradeTests(unittest.TestCase):
    def test_only_declared_controls_affect_pass(self):
        data = fixture()
        out = grade(data)
        self.assertTrue(out["pass"])
        self.assertNotIn("unused", out)
        self.assertEqual(out, json.loads(json.dumps(out)))
        self.assertEqual(out["methods"]["blind"]["actions"]["-1"], N)
        self.assertEqual(out["comparisons"]["blind"]["changed_actions"], N)
        self.assertEqual(out["comparisons"]["blind"]["changed_pairs"], 0)
        self.assertEqual(out["methods"]["inside"]["kind"]["return"]["both"], N // 4)
        self.assertEqual(out["methods"]["base"]["shift"]["true"]["n"], N // 2)
        data["controls"].append("blind")
        self.assertFalse(grade(data)["pass"])

    def test_whole_stream_exclusion_and_each_target(self):
        data = fixture()
        data["pred"]["base"][16:] = [0] * (N - 16)
        out = grade(data)
        self.assertFalse(out["pass"])
        self.assertEqual(out["comparisons"]["base"]["both"]["gap"], 16)
        self.assertEqual(out["comparisons"]["base"]["both"]["leave_min"], 0)
        data["pred"]["base"] = [1] * N
        out = grade(data)
        self.assertEqual(out["methods"]["base"]["overall"]["first"], N)
        self.assertEqual(out["methods"]["base"]["overall"]["second"], 0)
        self.assertFalse(out["pass"])

    def test_gains_losses_and_window_start(self):
        data = fixture()
        data["pred"]["inside"][1] = 17
        data["pred"]["base"][1] = 0
        out = grade(data)
        self.assertEqual(
            out["comparisons"]["base"]["both"],
            {"gain": N - 1, "loss": 1, "gap": N - 2, "leave_min": N - 18},
        )
        inside = out["methods"]["inside"]
        self.assertEqual(inside["kind"]["return"]["delays"]["1"], 1)
        self.assertEqual(
            inside["overall"]["delays"], {"0": 1343, "1": 1, "2": 0, "3": 0}
        )
        self.assertEqual(out["methods"]["base"]["overall"]["delays"]["3"], 1342)

    def test_wrong_recovery_excludes_latest_absent_and_correct_pairs(self):
        data = fixture()
        data["past"][0][-1] = 17
        data["past"][1][0] = 1
        data["answers"][2] = 17
        base = grade(data)["methods"]["base"]
        self.assertEqual(base["overall"]["wrong_restore"], N - 3)
        self.assertEqual(base["kind"]["novel"]["wrong_restore"], N // 4)

    def test_reject_invalid_dimensions_and_ids(self):
        for field, value in (
            ("ticks", 16.0),
            ("rows", 95),
            ("controls", []),
            ("controls", ["base", "base"]),
            ("controls", ["inside"]),
            ("controls", ["absent"]),
            ("answers", [256] * N),
            ("past", [[0, 1, 2]] * N),
            ("kind", ["other"] * N),
            ("shift", [0] * N),
            ("answers", [True] * N),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                grade({**fixture(), field: value})
        for field, key, value in (
            ("pred", "inside", [0] * (N - 1)),
            ("pred", "base", [1.5] * N),
            ("actions", "blind", [0] * N),
            ("actions", "inside", [-1] * N),
            ("actions", "base", [4] * N),
            ("actions", "unexpected", [3] * N),
        ):
            with self.subTest(field=field, key=key), self.assertRaises(ValueError):
                data = fixture()
                data[field][key] = value
                grade(data)
