"""Synthetic layouts and hard boundary cases for the intervention screen."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_probe_score import summarize


class TestProbeScore(unittest.TestCase):
    def setUp(self):
        self.layout = np.arange(32, dtype=np.int64).reshape(4, 8).T.copy()
        self.y = np.zeros((8, 8), dtype=bool)
        self.y[:, 1::2] = self.layout % 2 == 1
        self.trust = (self.layout % 3) / 2
        self.moved = np.ones_like(self.y)
        bad = ~self.y
        self.bits = {
            name: bad.copy()
            for name in (
                "erase",
                "31individual",
                "full",
                "virtual",
                "reverse",
                "legacy",
            )
        }
        self.bits.update(write=self.y.copy(), reapply=self.y.copy())

    def score(self):
        return summarize(self.bits, self.y, self.layout, self.trust, self.moved)

    def test_exclude_tool_not_batch(self):
        extra = self.y.copy()
        extra[:4, 0] ^= True
        self.bits["additional"] = extra
        result = self.score()
        json.dumps(result, sort_keys=True, allow_nan=False)
        self.assertEqual(result["arms"]["additional"]["scenarioHits"], [4] + [8] * 7)
        self.assertEqual(result["arms"]["additional"]["both"], 28)
        self.assertEqual(result["changed"], 64)
        self.assertEqual(result["fullGap"], 4)
        self.assertEqual(result["omissionGaps"], [0] + [4] * 7)
        self.assertFalse(result["passed"])
        # Two wrong rows in the same batch but in different tools.
        extra[:] = self.y
        extra[0, [0, 2]] ^= True
        self.assertTrue(self.score()["passed"])

    def test_reverse_and_legacy_only_constrain_full_score(self):
        for name in ("reverse", "legacy"):
            self.bits[name] = self.y.copy()
            result = self.score()
            self.assertEqual(result["fullGap"], 0)
            self.assertFalse(result["passed"])
            self.bits[name][0, 0] ^= True
            result = self.score()
            self.assertTrue(result["passed"])
            self.assertEqual(result["omissionGaps"], [56] * 8)

    def test_physical_groups_and_gain_direction(self):
        self.bits["write"][3, 1] ^= True
        self.bits["reapply"] = self.bits["write"].copy()
        self.bits["full"] = self.y.copy()
        self.bits["full"][0, 0] ^= True
        self.moved[:] = False
        self.moved[3, 1] = True
        result = self.score()
        self.assertEqual(result["arms"]["write"]["both"], 31)
        g = result["groups"]
        for key in ("opposite", "ko", "property", "active"):
            self.assertEqual(g[key]["direct"]["full"]["writeLosses"], 1)
            self.assertEqual(g[key]["direct"]["full"]["writeGains"], 0)
        for key in ("same", "en", "success", "inactive"):
            self.assertEqual(g[key]["direct"]["full"]["writeLosses"], 0)
            self.assertEqual(g[key]["direct"]["full"]["writeGains"], 1)
        for key in ("tool0", "trust0"):
            self.assertEqual(g[key]["direct"]["full"]["writeLosses"], 1)
            self.assertEqual(g[key]["direct"]["full"]["writeGains"], 1)
        self.assertEqual(g["trust0.5"]["rows"], 22)
        self.assertEqual(g["trust1"]["rows"], 20)
        self.assertEqual(g["active"]["writeHits"], 0)

    def test_reject_mismatches(self):
        for key in ("erase", "reapply"):
            self.bits[key][0, 0] ^= True
            with self.assertRaises(ValueError):
                self.score()
            self.bits[key][0, 0] ^= True
        self.trust[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.score()
        self.trust[0, 0] = 0
        self.layout[0, 0] = 1
        with self.assertRaises(ValueError):
            self.score()
