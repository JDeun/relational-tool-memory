"""Synthetic outcome and effect checks for shuffled tools and option pairs."""

import json
import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaydory_shift_metrics import score


class ShiftMetricsTest(unittest.TestCase):
    def setUp(self):
        self.layout = np.arange(32, dtype=np.int64).reshape(4, 8).T.copy()
        self.y = np.zeros((8, 8), dtype=bool)
        self.prior = np.zeros_like(self.y)
        self.arms = {"ours": self.y.copy(), "a": ~self.y, "b": ~self.y}

    def metrics(self):
        return score(self.layout, self.prior, self.y, self.arms, "ours", ("a", "b"))

    def test_all_binary_triples(self):
        # Compare every possible old/new/predicted pair against scalar subtraction.
        pairs = list(product((0, 1), repeat=2))
        cases = list(product(pairs, repeat=3))
        for start in (0, 32):
            block = cases[start : start + 32]
            self.prior, self.y, self.arms["a"] = [
                np.array(values, bool).reshape(8, 8)
                for values in zip(*block, strict=True)
            ]
            self.arms["ours"] = self.y
            out = self.metrics()
            json.dumps(out, allow_nan=False)
            stats = out["arms"]["a"]
            signed = magnitude = stability = both = same = 0
            for old, new, pred in block:
                x, y, z = [b - a for a, b in (old, new, pred)]
                signed += y == z
                magnitude += abs(y) == abs(z)
                stability += (x == z) == (x == y)
                both += new == pred
                same += x == y
            self.assertEqual(stats["signedHits"], signed)
            self.assertEqual(stats["magnitudeHits"], magnitude)
            self.assertEqual(stats["stabilityHits"], stability)
            self.assertEqual(stats["both"], both)
            self.assertEqual(stats["groups"]["effectStay"]["pairs"], same)
            self.assertEqual(stats["groups"]["effectChange"]["pairs"], 32 - same)
            self.assertEqual(stats["rows"], 64)
            self.assertEqual(stats["pairs"], 32)

    def test_omit_each_tool_and_reselect_best_control(self):
        self.arms["a"] = self.y.copy()
        self.arms["b"] = self.y.copy()
        self.arms["a"][0, [0, 2]] = True
        self.arms["b"][4:7, 0] = True
        report = self.metrics()
        self.assertEqual(report["arms"]["a"]["scenarioHits"], [7, 8, 7, 8, 8, 8, 8, 8])
        self.assertEqual(report["fullGap"], 2)
        self.assertEqual(report["omissionGaps"], [1, 0, 1, 2, 2, 2, 2, 2])
        self.assertFalse(report["passes"])
        self.arms["b"][0, 0] = True
        self.assertTrue(self.metrics()["passes"])
        self.arms["b"] = self.y.copy()
        self.assertFalse(self.metrics()["passes"])

    def test_asymmetric_row_groups_and_gain_direction(self):
        self.prior[3, 1] = True
        self.arms["ours"][3, 1] = True
        self.arms["a"] = self.y.copy()
        self.arms["a"][0, 0] = True
        groups = self.metrics()["arms"]["a"]["groups"]
        for name in ("ko", "property", "priorSuccess", "change", "effectChange"):
            self.assertEqual(groups[name]["candidateLosses"], 1)
            self.assertEqual(groups[name]["candidateGains"], 0)
        for name in ("en", "success", "priorFail", "stay", "effectStay"):
            self.assertEqual(groups[name]["candidateGains"], 1)
            self.assertEqual(groups[name]["candidateLosses"], 0)
        self.assertEqual(groups["priorSuccess"]["rows"], 1)
        self.assertEqual(groups["effectChange"]["rows"], 2)
        self.assertEqual(groups["tool0"]["hits"], 7)
        self.assertEqual(groups["tool0"]["pairs"], 4)

    def test_bad_layout_or_labels(self):
        self.arms["ours"] = self.y.astype(np.int8)
        with self.assertRaises(ValueError):
            self.metrics()
        self.arms["ours"] = self.y
        self.layout[0, 0] = 1
        with self.assertRaises(ValueError):
            self.metrics()
