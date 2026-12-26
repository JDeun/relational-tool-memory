"""Hand-set score and outcome arrays, independent of any recorded trials."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_axis_grade import grade
from rtm_repair_memodaydory_compass_grade import grade as compass_grade


def toy():
    ref = np.zeros((12, 6), np.int64)
    ref[:, 0] = ref[:, 3] = [0, 1, 2] * 4
    yes = np.zeros((12, 2), bool)
    yes[:3, 0] = True
    eligible = np.arange(12) < 3
    z = np.zeros(12, np.float64)
    z[:3] = 0.25
    p = np.zeros((3, 12), np.float64)
    p[0, :1] = 0.25
    p[1, :2] = 0.5
    p[2, :3] = 0.25
    stop = np.zeros((3, 9, 12, 2), bool)
    pred = np.zeros((3, 2, 9, 12, 2), bool)
    work = np.full((3, 9, 3), 90, np.int64)
    for model in range(3):
        for arm in (3, 4, 6, 8):
            stop[model, arm, : model + 1] = True
            work[model, arm, 0] -= 10 * (model + 1)
            if arm in (3, 4):
                pred[model, :, arm, : model + 1, 0] = True
    return {
        "p": p,
        "z": z,
        "ref": ref,
        "eligible": eligible,
        "stop": stop,
        "pred": pred,
        "work": work,
    }, yes


class AxisGrade(unittest.TestCase):
    def test_full_grades_and_new_eligible(self):
        raw, yes = toy()
        result = grade(raw, yes)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertTrue(result["coverage"])
        self.assertTrue(result["useful"])
        self.assertEqual(result["newEligible"], 2)
        self.assertEqual(result["newEligibleBoth"], 2)
        for i, name in enumerate(("pooled", "separate", "centered")):
            one = {k: raw[k][i] for k in ("pred", "stop", "work")}
            one["ref"] = raw["ref"]
            self.assertEqual(result["models"][name], compass_grade(one, yes))
            self.assertEqual(result["splits"][name]["eligible"]["accepted"], i + 1)
            for j in range(3):
                self.assertEqual(result["splits"][name][f"panel{j}"]["pairs"], 4)
        empty = result["splits"]["centered"]["wrongRelation"]
        self.assertEqual(empty["pairs"], 0)
        self.assertEqual(
            empty["absoluteScore"], {"min": None, "median": None, "max": None}
        )

    def test_ties_and_split_diagnostics(self):
        raw, yes = toy()
        # Predicted same on row 3 (strict zero), wrong direction on row 4,
        # wrong relation on 5, subthreshold direction on 6.
        raw["p"][2, 3:7] = [-0.25, 0.5, -0.75, np.nextafter(0.25, 0)]
        raw["z"][5] = 1
        result = grade(raw, yes)
        split = result["splits"]["centered"]
        self.assertEqual(split["same"]["pairs"], 8)
        self.assertEqual(split["conflict"]["pairs"], 4)
        self.assertEqual(split["wrongRelation"]["pairs"], 1)
        self.assertEqual(split["wrongRelation"]["oneWrong"], 1)
        self.assertEqual(split["rightRelation"]["oneWrong"], 0)
        overall = split["all"]
        self.assertEqual(overall["forcedA"], 10)
        self.assertEqual(overall["accepted"], 6)
        self.assertEqual(overall["acceptedA"], 5)
        self.assertEqual(overall["bothCorrect"], 4)
        self.assertEqual(overall["bothWrong"], 1)
        self.assertEqual(overall["oneWrong"], 1)
        self.assertEqual(
            split["conflict"]["absoluteScore"],
            {"min": 0.25, "median": 0.25, "max": 0.75},
        )
        self.assertTrue(result["coverage"])

    def test_coverage_and_usefulness_are_distinct(self):
        raw, yes = toy()
        raw["p"][2, 1] = -0.25
        bad_a = grade(raw, yes)
        self.assertEqual(bad_a["newEligibleBoth"], 1)
        self.assertFalse(bad_a["coverage"])
        self.assertFalse(bad_a["useful"])
        raw, yes = toy()
        raw["z"][2] = -0.25
        self.assertFalse(grade(raw, yes)["coverage"])
        for model in (0, 1):
            raw, yes = toy()
            raw["p"][model, :3] = 0.25
            self.assertFalse(grade(raw, yes)["coverage"])
        raw, yes = toy()
        raw["work"][2, 3] = raw["work"][2, 0]
        outcome = grade(raw, yes)
        self.assertTrue(outcome["coverage"])
        self.assertFalse(outcome["useful"])

    def test_empty_eligible_and_extreme_scores(self):
        raw, yes = toy()
        raw["eligible"].fill(False)
        raw["p"][2].fill(np.finfo(np.float64).max)
        result = grade(raw, yes)
        self.assertFalse(result["coverage"])
        self.assertFalse(result["useful"])
        self.assertEqual(result["newEligible"], 0)
        self.assertEqual(
            result["splits"]["centered"]["all"]["absoluteScore"]["median"],
            np.finfo(np.float64).max,
        )
        json.dumps(result, allow_nan=False)

    def test_reject_control_changes_and_malformed_arrays(self):
        for arm in (0, 1, 5):
            for key, index in (
                ("pred", (1, 1, arm, 0, 0)),
                ("stop", (2, arm, 0)),
                ("work", (1, arm, 1)),
            ):
                with self.subTest(arm=arm, key=key), self.assertRaises(ValueError):
                    raw, yes = toy()
                    raw[key][index] = 1
                    grade(raw, yes)
        raw, yes = toy()
        for k, v in raw.items():
            with self.subTest(key=k), self.assertRaises(ValueError):
                grade({**raw, k: v[:-1]}, yes)
            with self.subTest(key=k), self.assertRaises(ValueError):
                grade({**raw, k: v.astype(np.float32)}, yes)
        for k in ("p", "z"):
            with self.assertRaises(ValueError):
                grade({**raw, k: np.full_like(raw[k], np.nan)}, yes)
        with self.assertRaises(ValueError):
            grade(raw, yes.astype(np.uint8))
