"""Invented weighted decisions with direct parity, holds and strict cost gates."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_commit_metrics import summarize


def _example():
    old = np.array([[1, 0, 0, 1], [0, 1, 1, 1]], np.int8)
    truth = np.array([[1, 1, 1, 1], [1, 0, 0, 1]], np.int8)
    pred = np.full((9, 2, 4), -1, np.int8)
    pred[:2] = [[1, 0, 1, 0], [-1, -1, 1, 1]]
    prices = np.zeros((9, 2), np.int16)
    calls = np.zeros((9, 2), np.uint8)
    prices[:2] = [1, 3]
    calls[:2] = [1, 2]
    return pred, old, truth, prices, calls, np.array([2, 3], np.int64)


class CommitMetricsTest(unittest.TestCase):
    def test_weighted_decisions_and_prices(self):
        result = summarize(*_example())
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["weight"], 5)
        self.assertEqual(result["environments"], 2)
        self.assertEqual(result["arms"]["adaptive"], result["arms"]["direct"])
        a = result["arms"]["adaptive"]
        self.assertEqual(
            a["weighted"],
            {
                "correct": 7,
                "error": 7,
                "hold": 6,
                "trustGood": 5,
                "trustBad": 5,
                "reverseGood": 2,
                "reverseBad": 2,
                "units": 11,
                "calls": 8,
                "loss": 147,
            },
        )
        self.assertEqual(a["average"]["loss"], 147 / 5)
        self.assertEqual(a["average"]["correct"], 7 / 5)
        self.assertEqual(a["rates"]["correct"], 7 / 20)
        self.assertEqual(a["stopPriceHistogram"], [0, 2, 0, 3])
        self.assertEqual(result["arms"]["hold"]["weighted"]["loss"], 80)
        self.assertFalse(result["passed"])

    def test_strict_all_seven_and_direct_excluded(self):
        pred, old, truth, prices, calls, w = data = _example()
        pred[:2] = truth
        result = summarize(*data)
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["weightedLossGaps"]), 7)
        self.assertNotIn("direct", result["weightedLossGaps"])
        for i in range(2, 9):
            p, u, c = pred.copy(), prices.copy(), calls.copy()
            p[i], u[i], c[i] = p[0], u[0], c[0]
            self.assertFalse(summarize(p, old, truth, u, c, w)["passed"])

    def test_same_loss_with_different_prices(self):
        pred, old, truth, prices, calls, weights = _example()
        pred[:2] = truth
        weights[:] = 1
        prices[:2] = 2
        calls[:2] = 1
        pred[4] = truth
        pred[4, 1, 2] = -1
        result = summarize(pred, old, truth, prices, calls, weights)
        self.assertEqual(result["weightedLossGaps"]["immediate"], 0)
        self.assertFalse(result["passed"])

    def test_overflow_and_unrounded_gate(self):
        pred, old, truth, prices, calls, _ = _example()
        pred[:3] = truth
        prices[:3] = 1
        calls[:3] = 1
        prices[2, 1] = 2
        weights = np.array([2**64 - 1, 1], np.uint64)
        result = summarize(pred, old, truth, prices, calls, weights)
        self.assertEqual(result["weight"], 2**64)
        self.assertEqual(result["arms"]["hold"]["weighted"]["loss"], 16 * 2**64)
        self.assertEqual(result["weightedLossGaps"]["fixed"], 1)
        self.assertEqual(
            result["arms"]["adaptive"]["average"]["loss"],
            result["arms"]["fixed"]["average"]["loss"],
        )
        self.assertTrue(result["passed"])
        json.dumps(result, allow_nan=False)

    def test_direct_must_match_every_row(self):
        for i, index, value in ((0, (1, 0, 0), 0), (3, (1, 0), 2), (4, (1, 1), 3)):
            data = _example()
            data[i][index] = value
            with self.assertRaises(ValueError):
                summarize(*data)

    def test_bad_shapes_dtypes_and_ranges(self):
        for i in range(6):
            data = list(_example())
            x = data[i]
            for invalid in (x[:-1], x.astype(float), x.astype(bool)):
                data[i] = invalid
                with self.assertRaises(ValueError):
                    summarize(*data)
        for i, bad in (
            (0, -2),
            (0, 2),
            (1, -1),
            (2, 2),
            (3, 4),
            (3, 0),
            (4, 4),
            (4, 2),
            (5, 0),
            (5, -1),
        ):
            data = _example()
            data[i].flat[0] = bad
            with self.assertRaises(ValueError):
                summarize(*data)


if __name__ == "__main__":
    unittest.main()
