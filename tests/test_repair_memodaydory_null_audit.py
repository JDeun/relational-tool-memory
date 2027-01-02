"""Training-only diagnostics on arrays constructed in memory."""

import json
import unittest
from itertools import permutations

import numpy as np
import rtm_repair_memodaydory_null_audit as check
import rtm_repair_memodaydory_site_score as frozen
from test_repair_memodaydory_site_score import _fixture


class DiagnosticTests(unittest.TestCase):
    def test_grouped_labels_and_site_search(self):
        truth = np.array([[True, False], [False, True], [True, False], [False, False]])
        rng = np.random.default_rng(322)
        groups = np.arange(8) // 2
        operators = [
            np.where(groups[:, None] == groups[None, :], 0, rng.normal(size=(8, 8)))
            for _ in range(3)
        ]
        out = check.permutation_maximum(operators, truth)
        hist = [0] * 9
        for labels in permutations(truth):
            y = np.concatenate(labels)
            scores = [op @ np.where(y, 1.0, -1.0) for op in operators]
            count = max(np.sum((x > check.ZERO) == y) for x in scores)
            hist[count] += 1
        self.assertEqual(out["orders"], 24)
        self.assertEqual(out["equalToOriginalTarget"], 2)
        self.assertEqual(out["maximumHistogram"], hist)
        self.assertEqual(out["atLeastObserved"], sum(hist[out["observedMaximum"] :]))
        self.assertIsNone(check.permutation_maximum([], truth))
        operators[0][0, 1] = 0.125
        with self.assertRaisesRegex(ValueError, "Own-scenario"):
            check.permutation_maximum(operators, truth)

    def test_full_comparison_and_repeated_batch(self):
        raw, y, layout, _, _ = _fixture()
        primary = frozen.score(raw, y, layout, width=3)
        result = check.analyze(raw, layout, y, primary)
        self.assertTrue(result["matches"])
        self.assertEqual(result["permutation"]["orders"], 40320)
        self.assertEqual(
            result["primaryResources"]["firstPeak"], {"peakBytes": 16, "extraBytes": 12}
        )
        self.assertEqual(
            result["replaceFirstBatch"]["firstPeak"], {"peakBytes": 0, "extraBytes": 0}
        )
        self.assertEqual(result["replaceFirstBatch"]["ranked"], [])
        self.assertEqual(result["primaryResources"]["roomBefore42"], list(range(12)))
        self.assertEqual(result["majority"], sum(result["majorityByScenario"]))
        json.dumps(result, allow_nan=False)
        primary["sites"][0]["prefix"]["ns"] += 1
        with self.assertRaisesRegex(ValueError, "cost mismatch"):
            check.analyze(raw, layout, y, primary)

    def test_numerical_tie_applies_to_permutation_only(self):
        truth = np.ones((2, 1), bool)
        block = np.array([[0.0, 1e-13], [2e-12, 0.0]])
        self.assertEqual(
            check.permutation_maximum([block], truth)["observedMaximum"], 1
        )
        y = np.ones((2, 1)) * 1e-13
        normal = check.agreement(y, y, {"correct": 2, "byScenario": [1, 1]}, truth)
        self.assertEqual(normal["correct"], 2)
        self.assertEqual(normal["nearZero"], 2)
