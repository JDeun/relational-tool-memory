"""Synthetic-only checks of blocked uncertainty and paired cost comparisons."""

import unittest

import numpy as np
from rtm_repair_memodaydory_repeat import costs, report, summarize
from rtm_repair_memodaydory_repeatcheck import verify


class Replication(unittest.TestCase):
    def test_ties_do_not_inflate_confidence(self):
        for n in (1, 2):
            d = np.zeros((n, 8), np.int64)
            self.assertEqual(summarize(d)["p"], 1.0)
            d[:, 0] = 2
            res = summarize(d)
            self.assertEqual(res["p"], 2 / 2**n)
            self.assertEqual(res["omit"], [2 * n - 2, 2 * n])
            self.assertEqual(res["counts"], [n, 7 * n, 0])
            with self.assertRaises(AssertionError):
                verify(d, {**res, "p": 0.0})
        with self.assertRaises(ValueError):
            summarize(np.full((1, 8), 9))

    def test_panel_offsets_preserved(self):
        a, b = np.zeros((9, 8), np.int64), np.zeros((13, 8), np.int64)
        a[3] = 1
        b[4] = 2
        output = report([{"perContext": x} for x in (a, b)])
        self.assertEqual(output["commonHits"], [0, 0, 0, 8, 16])
        self.assertEqual(output["stats"]["net"], -8)
        self.assertEqual(output["stats"]["ci"], [-8.0, -8.0])
        self.assertEqual(output["available"], 128)

    def test_omit_same_batch_and_empty_denominator(self):
        for arms, candidate in ((9, 7), (13, 10)):
            times = np.tile(np.arange(1, 9, dtype=np.int64) * 10**9, (arms, 1))
            hits = np.ones_like(times)
            hits[3, :] = 2
            hits[candidate, :] = 0
            hits[candidate, 0] = 8
            times[4, -1] += 10**9
            result = costs({"ns": times}, hits, 2, candidate)
            self.assertAlmostEqual(result["p95Seconds"][4], 8.3)
            ratio = result["perHitRatio"]
            self.assertEqual(ratio["3/2"]["range"], [0.5, 0.5])
            self.assertEqual(ratio["3/4"]["values"][-1], 0.5)
            self.assertAlmostEqual(ratio["3/4"]["full"], 18 / 37)
            self.assertIsNone(ratio[f"{candidate}/2"]["values"][0])
