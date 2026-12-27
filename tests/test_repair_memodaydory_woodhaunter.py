import unittest

import rtm_repair_memodaydory_woodhaunter as t
import torch


class Scoring(unittest.TestCase):
    def test_scores(self):
        x = torch.tensor([0, 0, 1, 1])
        out = t.grade({"logistic": 1 - x, "left": torch.zeros_like(x)}, x)["arms"]
        self.assertEqual(out["logistic"]["pairs"], 2)
        self.assertEqual(out["left"]["brier"], 0.5)
        self.assertEqual(out["left"]["correct"], 2)
        self.assertEqual(out["left"]["pairs"], 1)
