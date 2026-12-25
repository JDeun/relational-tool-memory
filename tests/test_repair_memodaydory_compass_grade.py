"""Small hand-built paired exit traces, independent of trained readouts."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_compass_grade import grade


def toy():
    # Three interleaved situations, each represented in all three batches.
    ref = np.zeros((12, 6), np.int64)
    ref[:, 3] = [42, 17, 71] * 4
    yes = np.tile([True, False], (12, 1))
    stop = np.zeros((9, 12, 2), bool)
    stop[:, 4, 0] = True
    stop[[3, 4, 6, 8], :3] = True
    pred = np.tile(yes, (2, 9, 1, 1))
    pred[0, :, :3] = ~yes[:3]
    pred[1, :, :3, 0] = False
    pred[:, [3, 4], :3] = yes[:3]
    work = np.full((9, 3), 30, np.int64)
    work[[3, 4, 6, 8], 0] = 5
    return {"ref": ref, "pred": pred, "stop": stop, "work": work}, yes


class CompassGrade(unittest.TestCase):
    def test_marginal_hits_are_distinct_from_fixes(self):
        raw, yes = toy()
        result = grade(raw, yes)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result["situations"], [17, 42, 71])
        self.assertEqual(result["fallbacks"], [2, 8])
        self.assertTrue(result["useful"])
        self.assertTrue(result["sameAs4"])
        self.assertFalse(result["unique"])
        paths = result["paths"]
        self.assertEqual(paths["0"]["marginalAccuracy"], [None, None])
        self.assertEqual(paths["0"]["both"], [9, 9])
        self.assertEqual(paths["6"]["newWrong"], [6, 3])
        self.assertEqual(paths["6"]["marginalAccuracy"], [0, 0.5])
        learned = paths["3"]
        self.assertEqual(learned["exits"], 7)
        self.assertEqual(learned["additionalExits"], 6)
        self.assertEqual(learned["additionalPairs"], 3)
        self.assertEqual(learned["newCorrect"], [6, 6])
        self.assertEqual(learned["fixed"], [6, 3])
        self.assertEqual(learned["lost"], [0, 0])
        self.assertEqual(learned["unchanged"], [18, 21])
        self.assertEqual(learned["hits"], [24, 24])
        self.assertEqual(learned["both"], [12, 12])
        self.assertEqual(learned["tokenLayers"], 65)
        self.assertEqual(learned["leaveOneOutMin"], [4, 2])
        self.assertEqual(learned["leaveOneOutMax"], [4, 2])
        comparisons = result["relative_to"]
        self.assertEqual(set(comparisons), set("01245678"))
        self.assertEqual(comparisons["4"]["changed"], [[], []])
        self.assertEqual(comparisons["0"]["fixed"][1], [[0, 0], [1, 0], [2, 0]])
        self.assertEqual(comparisons["6"]["margin"], [6, 3])

    def test_unique_requires_both_fallbacks_and_both_extra_controls(self):
        raw, yes = toy()
        raw["pred"][:, 4] = raw["pred"][:, 6]
        self.assertTrue(grade(raw, yes)["unique"])
        for control in (4, 8):
            for fallback in range(2):
                pred = raw["pred"].copy()
                pred[fallback, control] = yes
                result = grade({**raw, "pred": pred}, yes)
                self.assertTrue(result["useful"])
                self.assertFalse(result["sameAs4"])
                self.assertFalse(result["unique"])

    def test_group_exclusion_can_erase_a_lead(self):
        raw, yes = toy()
        raw["pred"][0, 6, :3] = yes[:3]
        raw["pred"][0, 6, 1, 0] = False
        result = grade(raw, yes)
        self.assertFalse(result["useful"])
        relative = result["relative_to"]["6"]
        self.assertEqual(relative["margin"], [1, 3])
        self.assertEqual(relative["leaveOneOut"], [[0, 1, 1], [2, 2, 2]])
        self.assertEqual(relative["leaveOneOutMin"], [0, 2])
        self.assertEqual(relative["leaveOneOutMax"], [1, 2])

    def test_one_lost_answer_or_tied_work_vetoes_improvement(self):
        raw, yes = toy()
        raw["pred"][1, 3, 2, 1] = True
        result = grade(raw, yes)
        self.assertEqual(result["relative_to"]["0"]["lost"], [[], [[2, 1]]])
        self.assertEqual(result["paths"]["3"]["newWrong"], [0, 1])
        self.assertEqual(result["paths"]["3"]["leaveOneOutMin"], [4, 1])
        self.assertFalse(result["useful"])
        raw, yes = toy()
        raw["work"][:] = np.iinfo(np.int64).max
        result = grade(raw, yes)
        self.assertEqual(
            result["paths"]["3"]["tokenLayers"], 3 * int(raw["work"][0, 0])
        )
        self.assertFalse(result["useful"])

    def test_bad_masks_and_shapes(self):
        for key, index, value in (
            ("work", (1, 1), -1),
            ("ref", (1, 3), 42),
            ("stop", (4, 0, 0), False),
            ("stop", (6, 0), False),
            ("stop", (8, 1), False),
            ("stop", (7, 4, 0), False),
            ("stop", (7, 4, 1), True),
        ):
            with self.subTest(key=key, index=index), self.assertRaises(ValueError):
                raw, yes = toy()
                raw[key][index] = value
                grade(raw, yes)
        raw, yes = toy()
        for k, a in raw.items():
            with self.subTest(k=k), self.assertRaises(ValueError):
                grade({**raw, k: a[:-1]}, yes)
            with self.subTest(k=k), self.assertRaises(ValueError):
                grade({**raw, k: a.astype(np.float32)}, yes)
        for labels in (yes[:, :1], yes.astype(np.uint8), yes[:-1], yes[:0]):
            with self.assertRaises(ValueError):
                grade(raw, labels)
