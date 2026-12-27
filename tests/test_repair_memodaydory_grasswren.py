import unittest

import rtm_repair_memodaydory_grasswren as m
import torch


class Check(unittest.TestCase):
    def test_unchanged(self):
        x = torch.full((4,), 0.75)
        z = m.check(x, x, lambda idx: torch.ones(len(idx)))
        self.assertEqual(z["early"], 0)
        self.assertEqual(z["estimated_gain"], 0)
        self.assertFalse(z["stop"])

    def test_evidence(self):
        x = torch.ones(32)
        z = m.check(1 - x, x, lambda idx: torch.where(idx < 14, 1.0, -1.0))
        self.assertEqual(z["early"], 14)
        self.assertEqual(z["changed"], 32)
        self.assertTrue(z["stop"])
        self.assertFalse(z["end"])
        self.assertLess(z["estimated_gain"], 0.0)

    def test_neutral(self):
        w = torch.tensor([0.25, 0.25, 0.50])
        self.assertTrue(torch.equal(m.estimate(torch.ones(2, 3), w), w))
