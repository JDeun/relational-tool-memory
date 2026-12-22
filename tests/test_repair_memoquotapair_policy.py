import unittest

import numpy as np
from rtm_repair_memoquotapair_policy import matched


class MatchedTest(unittest.TestCase):
    def test_only_interactions(self):
        x = {
            k: np.zeros(2)
            for k in (
                "tokens",
                "positions",
                "laneIDs",
                "amountIDs",
                "markers",
                "keys",
                "steps",
                "task",
                "layer",
            )
        }
        x["loss"] = np.ones((2, 64))
        y = {k: v.copy() for k, v in x.items()}
        with self.assertRaises(ValueError):
            matched(x, y)
        for k in ("slot", "external"):
            y[k + "_encode.3.cross.weight"] = np.zeros((8, 10))
        y["loss"][:, 1:] = 0
        matched(x, y)
        y["loss"][0, 0] = 0
        with self.assertRaises(AssertionError):
            matched(x, y)
