"""VANG local decision costs."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_vang as v


class Objective(unittest.TestCase):
    def test_change_from_zero(self):
        self.assertEqual(v.gain(0, [1, 1, 1, 1]), 2)
        self.assertEqual(v.gain(1, [1, 1, 1, 1]), -2)
        self.assertEqual(v.gain(3, [3, 1, 1, 1]), 0)
        self.assertEqual(v.gain(2, [4, 1, 1, 1]), 1)

    def test_skip_damaging_edits(self):
        cells = {(1, None): [Q(1, 4)] * 4}
        result = v.maximize(cells)
        self.assertEqual(result["change11"], 0)
        self.assertEqual(result["revised"], Q(3, 4))

    def test_take_corrective_edits(self):
        cells = {(0, None): [Q(1, 4)] * 4}
        result = v.maximize(cells)
        self.assertEqual(result["revised"], Q(11, 40))
        self.assertEqual(result["changeOther"], Q(1, 20))
