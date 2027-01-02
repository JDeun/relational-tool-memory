import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_woodlark as w


class Hand(unittest.TestCase):
    def test_one_head(self):
        self.assertEqual(
            w.widths(1, 1), {"q": 64, "k": 192, "v": 96, "a": 1, "b": 3, "z": 32}
        )
        ops = w.operations(1, 1)
        self.assertEqual(ops["conv"], 352 * 4)
        self.assertEqual(ops["prediction"], 6144)
        self.assertEqual(ops["outer"], 6144)
        self.assertEqual(ops["lookup"], 352 * 4 + 8 * 2048 + 96)
        self.assertEqual(ops["input"], 388 * 3072)

    def test_table_and_retention(self):
        mem = w.storage(1, 1)
        self.assertEqual(mem["state"], {"elements": 2048, "bytes": 8192})
        self.assertEqual(mem["history"]["elements"], 352 * 3)
        small = mem["lookups"]["32"]
        self.assertEqual(small["table"]["elements"], 32 * 388)
        self.assertEqual(
            small["retainInputOnMiss"]["bytes"] - small["hitOnly"]["bytes"],
            3072 * 388 * 4,
        )
        self.assertTrue(small["retainSmallerThanBaseline"])
        self.assertFalse(mem["lookups"]["512"]["retainSmallerThanBaseline"])
        self.assertFalse(mem["lookups"]["8192"]["tableSmallerThanInput"])

    def test_group_includes_shared_keys(self):
        self.assertEqual(w.widths(1, 12)["k"], 192)
        self.assertEqual(w.widths(1, 12)["v"], 1152)
        self.assertEqual(
            w.operations(8, 96)["baseline"], 8 * w.operations(1, 12)["baseline"]
        )

    def test_cost_crossings(self):
        ref = w.direct()
        self.assertEqual(ref["bytes"], (24 * 8 + 4) * 512)
        self.assertEqual(ref["multiplications"], 27 * 512)
        self.assertEqual(ref["folded"], 26 * 512)
        out = w.thresholds(100, 10, 3)
        self.assertEqual(out["earlyBypassThreshold"], F(10, 3))
        self.assertEqual(
            out["selectiveAfterKThresholds"], [F(3, 10), F(1, 5), F(1, 10), 0]
        )
        self.assertEqual(out["allDirectPlusGroup"], 130)
