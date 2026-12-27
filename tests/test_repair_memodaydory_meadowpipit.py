import unittest

import rtm_repair_memodaydory_meadowpipit as m
import torch


class Echo:
    def layer(self, h, j):
        return h + h.roll(1, 1) + h.roll(1, 2)


class Gate(unittest.TestCase):
    def test_leak(self):
        x = torch.zeros((1, 10, 8), dtype=m.D)
        for key, expect in (("protect", True), ("shield", False)):
            y = m.suffix(Echo(), x, 1, key)
            self.assertEqual(bool(y[-1][0, 9].any()), expect)
            self.assertEqual(float(y[-1][0, 8, 0]), 1)
