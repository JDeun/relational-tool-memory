"""Independent scalar checks on artificial translated predictions."""

import json
import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaydory_ladder_metrics import score


def _reference(bits, truth, candidate):
    results = {
        "hits": 0,
        "both": 0,
        "signed": 0,
        "byTool": [0] * 8,
        "byLanguage": [0] * 2,
        "bySetting": [0] * 2,
        "omissions": [0] * 8,
        "gains": 0,
        "losses": 0,
        "effectHits": 0,
        "stableHits": 0,
    }
    for t, c, lang in product(range(8), range(6), range(2)):
        y = truth[t, c].tolist()
        pred = bits[t, c, lang].tolist()
        results["both"] += pred == y
        results["signed"] += pred[1] - pred[0] == y[1] - y[0]
        for k in range(2):
            correct = y[k] == pred[k]
            our_hit = bool(candidate[t, c, lang, k]) == y[k]
            results["gains"] += our_hit and not correct
            results["losses"] += correct and not our_hit
            if correct:
                results["hits"] += 1
                results["byTool"][t] += 1
                results["byLanguage"][lang] += 1
                results["bySetting"][k] += 1
                results["effectHits" if y[0] != y[1] else "stableHits"] += 1
                for excluded in range(8):
                    if excluded != t:
                        results["omissions"][excluded] += 1
    return results


class LadderMetricsTest(unittest.TestCase):
    def setUp(self):
        self.y = np.zeros((8, 6, 2), bool)
        self.controls = ("folded", "a", "b")
        self.arms = {
            k: np.zeros((8, 6, 2, 2), bool) for k in (*self.controls, "positive")
        }

    def test_scalar_reference(self):
        rng = np.random.default_rng(24731)
        y = rng.random(self.y.shape) < 0.35
        arms = {k: rng.random(v.shape) < 0.6 for k, v in self.arms.items()}
        result = score(arms, y, self.controls)
        json.dumps(result, allow_nan=False)
        for k, values in arms.items():
            self.assertEqual(result["arms"][k], _reference(values, y, arms["positive"]))

    def test_folded_tie_and_omission_reselect(self):
        self.arms["a"][:2, 0, 0, 0] = True
        self.arms["b"][2, :3, 1, 1] = True
        result = score(self.arms, self.y, self.controls)
        self.assertEqual(result["fullGap"], 0)
        self.assertEqual(result["strongest"], ["folded"])
        self.assertFalse(result["passes"])
        other = result["withoutFolded"]
        self.assertEqual(other["strongest"], ["a"])
        self.assertEqual(other["fullGap"], 2)
        self.assertEqual(other["omissionGaps"], [1, 1, 0, 2, 2, 2, 2, 2])
        self.assertFalse(other["passes"])
        self.arms["b"][0, 0, 0, 0] = True
        self.assertTrue(
            score(self.arms, self.y, self.controls)["withoutFolded"]["passes"]
        )
        self.arms["folded"][:2, 0, 0, 0] = True
        final = score(self.arms, self.y, self.controls)
        self.assertEqual(final["strongest"], ["folded", "a"])
        self.assertTrue(final["passes"])

    def test_both_wrong_can_still_predict_zero_effect(self):
        self.arms["a"].fill(True)
        arm = score(self.arms, self.y, self.controls)["arms"]["a"]
        self.assertEqual(arm["both"], 0)
        self.assertEqual(arm["signed"], 96)
        self.assertEqual(arm["gains"], 192)
        self.assertEqual(arm["losses"], 0)

    def test_reject_missing_controls_or_malformed_axes(self):
        for controls in (
            ("a", "b"),
            ("folded",),
            ("folded", "missing"),
            ("folded", "positive"),
        ):
            with self.assertRaises(ValueError):
                score(self.arms, self.y, controls)
        with self.assertRaises(ValueError):
            score(self.arms, self.y[..., None], self.controls)
        self.arms["a"] = self.arms["a"].astype(np.int8)
        with self.assertRaises(ValueError):
            score(self.arms, self.y, self.controls)
