import unittest

import numpy as np
from rtm_repair_memodayaxis_policy import check


class AxisPolicyTest(unittest.TestCase):
    def setUp(self):
        self.ep = {
            "prob": np.full((2, 2, 64), 0.5),
            "order": np.tile(np.arange(7), (16, 1)),
        }
        row = {
            k: np.zeros((7, 2, 64, 4))
            for k in ("score", "pred", "early", "mid", "delta", "q", "tokens")
        }
        self.raw = row | {
            "order": self.ep["order"],
            "late": np.zeros(64),
            "positions": np.zeros(64),
            "gate": np.ones(64, dtype=bool),
            "diagnostic": np.zeros((3, 64)),
            "general": np.zeros((24, 4)),
        }

    def test_diagnostic(self):
        self.raw["diagnostic"][0, 1] = 1
        self.assertEqual(check(self.raw, self.ep)["ownChanges"], 1)
        self.raw["diagnostic"][1, 1] = 1
        with self.assertRaises(AssertionError):
            check(self.raw, self.ep)

    def test_correction(self):
        self.raw["q"][[1, 2, 3, 5], 0, 0, 1] = -0.4
        self.raw["delta"][[1, 2, 3, 5], 0, 0, 1] = -0.2
        with self.assertRaises(AssertionError):
            check(self.raw, self.ep)
        self.raw["score"][2, 0, 0, 1] = -0.2
        check(self.raw, self.ep)
