import unittest

import rtm_repair_memodaydory_longbill as m
import torch


class Verification(unittest.TestCase):
    def test_ties(self):
        s = torch.zeros(m.VERIFY + 2, 4, dtype=m.D)
        s[-2:, 1] = 1
        y = torch.ones(m.VERIFY, dtype=m.D)
        name, weights, v = m.select(s, y)
        self.assertEqual(name, "off")
        self.assertEqual(weights.tolist(), [0.25] * 4)
        self.assertEqual(v["direct"].tolist(), [0.25] * 2)
        s[: m.VERIFY, 1] = 0.75
        name, weights, v = m.select(s, y)
        self.assertEqual(name, "tiny")
        self.assertGreater(float(weights[1]), 0.9999)
