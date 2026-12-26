"""Fabricated score tables for the strict agreement and full-replay screen."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_sprout_cost import summarize


def _example():
    positive = np.ones((8, 8), np.float64)
    joint = positive.copy()
    joint[:, 7] = -1
    early = {k: (joint.copy(), -positive) for k in ("base", "virtual", "reverse")}
    early["write"] = (joint.copy(), positive)
    # Replaying always loses the first row in a scenario and rescues the last.
    margin = np.ones((8, 8), np.float32)
    margin[:, 0] = -1
    y = np.ones_like(margin, dtype=bool)
    layout = np.arange(32, dtype=np.int64).reshape(8, 4)
    past = {"base": {"hits": np.int64(48), "omissionHits": [42] * 8}}
    return early, margin, y, past, layout


class TestSproutCost(unittest.TestCase):
    def test_all_gates(self):
        result = summarize(*_example())
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["passed"])
        self.assertEqual(result["fullGap"], 8)
        self.assertEqual(result["omissionGaps"], [7] * 8)
        self.assertEqual(result["fullGaps"]["past:base"], 16)
        self.assertEqual(result["fullGaps"]["base"], 16)
        write = result["arms"]["write"]
        self.assertEqual(write["hits"], 64)
        self.assertEqual(write["both"], 32)
        self.assertEqual(write["scenarioHits"], [8] * 8)
        self.assertEqual(write["omissionHits"], [56] * 8)
        self.assertEqual(write["earlyHits"], 56)
        self.assertEqual(write["pendingByBatch"], [1] * 8)
        self.assertEqual(write["rowLayers"], 544)
        base = result["arms"]["base"]
        self.assertEqual(base["both"], 16)
        self.assertEqual(base["pending"], 56)
        self.assertEqual((base["writeGains"], base["writeLosses"]), (16, 0))
        self.assertEqual(result["arms"]["late"]["hits"], 0)
        self.assertNotIn("pending", result["arms"]["joint"])

    def test_strict_sign_and_slot_permutation(self):
        early, margin, y, past, layout = _example()
        layout = layout.T.copy().reshape(8, 4)
        for joint, late in early.values():
            joint[0, 0] = 0
            joint[0, 1] = -0.0
        early["write"][1][0, 2] = 0
        early["write"][1][0, 3] = -0.0
        early["write"][1][0, 7] = -1
        early["base"][1][0, 0] = 1
        margin[0, 1] = 0
        y[0, 7] = False
        result = summarize(early, margin, y, past, layout)
        write = result["arms"]["write"]
        self.assertEqual(write["pendingByBatch"], [2, 0, 2, 0, 0, 0, 3, 4])
        self.assertEqual(write["earlyHits"], 53)
        self.assertEqual(write["hits"], 62)
        self.assertEqual(write["both"], 31)
        self.assertEqual(result["arms"]["unmodified"]["writeLosses"], 0)
        self.assertEqual(result["arms"]["joint"]["writeLosses"], 0)
        self.assertEqual(result["arms"]["late"]["writeLosses"], 1)

    def test_full_and_omission_ties(self):
        early, margin, y, past, layout = _example()
        early["reverse"] = early["write"]
        tied = summarize(early, margin, y, past, layout)
        self.assertFalse(tied["accuracy"])
        self.assertTrue(tied["robust"])
        self.assertFalse(tied["passed"])
        late = early["write"][1].copy()
        late[0, 7] = -1
        early["reverse"] = (early["write"][0], late)
        self.assertTrue(summarize(early, margin, y, past, layout)["passed"])
        past["reverse"] = {"hits": 63, "omissionHits": [56] + [55] * 7}
        tied = summarize(early, margin, y, past, layout)
        self.assertEqual(tied["fullGap"], 1)
        self.assertEqual(tied["omissionGaps"], [0] + [1] * 7)
        self.assertFalse(tied["passed"])

    def test_cost_boundary_and_peak_proxy_tie(self):
        for extra in (1, 2):
            args = _example()
            late = args[0]["write"][1]
            late[:, 1:4] = 0
            late[:extra, 4] = 0
            result = summarize(*args)
            self.assertEqual(
                result["arms"]["write"]["rowLayers"], 128 + 52 * (32 + extra)
            )
            self.assertEqual(result["passed"], extra == 1)
            self.assertEqual(result["lowerRowLayers"], extra == 1)
        args = _example()
        args[0]["write"][1][0, 1:7] = 0
        result = summarize(*args)
        self.assertTrue(result["fewerPending"])
        self.assertTrue(result["lowerRowLayers"])
        self.assertFalse(result["lowerMaxPendingProxy"])
        self.assertFalse(result["passed"])

    def test_invalid(self):
        early, margin, y, past, layout = _example()
        for wrong in (
            (early, margin.astype(float), y, past, layout),
            (early, margin, y.astype(int), past, layout),
            (early, margin, y, past, layout * 0),
            (early, margin, y, {"x": {"hits": 10, "omissionHits": [10] * 8}}, layout),
            ({}, margin, y, past, layout),
            (
                {**early, "write": (-early["write"][0], early["write"][1])},
                margin,
                y,
                past,
                layout,
            ),
        ):
            with self.assertRaises(ValueError):
                summarize(*wrong)
        early["base"][1][3, 4] = np.nan
        with self.assertRaises(ValueError):
            summarize(early, margin, y, past, layout)


if __name__ == "__main__":
    unittest.main()
