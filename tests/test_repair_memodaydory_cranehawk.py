import unittest

import rtm_repair_memodaydory_cranehawk as h
import torch


class Details(unittest.TestCase):
    def test_question(self):
        g = torch.Generator().manual_seed(45109348)
        x, y = h.general(g, 48)
        self.assertTrue(torch.equal((x[1::2, 3, 2] - x[1::2, -1, 2]).sign(), y[1::2]))

    def test_event(self):
        row = ((1, "V", 1), (-1, "C", -1))
        self.assertEqual(h.feature(row, 1), [-1, 1, 0, 1, -1, 0])
