import unittest

import rtm_repair_memodaydory_crestedtit as t


class Counts(unittest.TestCase):
    def test_bounds(self):
        for r in t.RANKS:
            x = t.cost(r)
            if x["threshold"] is not None:
                d = x["raw"] - x["fused"]
                self.assertTrue(
                    d * (x["threshold"] - 1) <= x["setup"] < d * x["threshold"]
                )
            else:
                self.assertGreaterEqual(x["fused"], x["raw"])
            self.assertEqual(t.cost(r, False)["setup"], 0)
