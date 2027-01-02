import unittest

from rtm_bfcl_score import compare, counts, paired, passing


class ScoreTest(unittest.TestCase):
    def test_same_index_is_not_same_function(self):
        a = {"scores": {"base": [9, 8, 4], "middle": [0, 1, 3]}, "order": [2, 1, 0]}
        b = {"scores": {"base": [10, 9, 7], "middle": [4, 2, 1]}, "order": [1, 0, 2]}
        out = paired(a, b, "base")
        self.assertEqual(out[:4], (2, 1, 1, True))
        x = counts(1, out)
        self.assertEqual(
            [x[k] for k in ("both", "mean", "first", "second", "one")], [0, 1, 0, 1, 1]
        )
        self.assertEqual(paired(a, b, "external")[:3], (2, 1, 1))
        b["scores"]["base"] = [8, 4, 9]
        aligned = counts(2, paired(a, b, "base"))
        self.assertEqual((aligned["both"], aligned["same_slot"]), (1, 0))

    def test_tie(self):
        a = {"scores": {"m": [2.0, 2.0]}, "order": [0, 1]}
        b = {"scores": {"m": [2.0, 2.0]}, "order": [1, 0]}
        self.assertEqual(paired(a, b, "m"), (0, 1, 0, True, True, True, True))

    def test_remove_group(self):
        yes = counts(1, (1, 1, 1, False, False, False, False))
        no = counts(0, (1, 1, 1, False, False, False, False))
        delta = compare([yes, yes, no], [no, no, yes], [4, 4, 7])
        self.assertEqual(
            delta["mean"],
            {
                "gap": 1,
                "gain": 2,
                "loss": 1,
                "leave_group_min": -1,
                "leave_group_max": 2,
            },
        )
        parts = {
            p: {
                "differences": {
                    "06_aligned_vs_06_" + k: delta for k in ["base", "slot"]
                }
            }
            for p in ("all", "rest", "large")
        }
        self.assertFalse(passing(parts, "06")["passed"])
        for k in ("mean", "both"):
            delta[k]["leave_group_min"] = 1
        self.assertTrue(passing(parts, "06")["passed"])
