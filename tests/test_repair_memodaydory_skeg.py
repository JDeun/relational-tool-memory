"""Exact geometry checks for SKEG."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_skeg as s


class Skeg(unittest.TestCase):
    def test_changes_crossing(self):
        self.assertEqual(s.changes(F(1, 4), F(5, 8)), (F(1, 4), F(1, 8)))
        self.assertEqual(s.changes(F(3, 4), F(5, 8)), (F(1, 8), F(0)))

    def test_center(self):
        for k in (1, 2, 3):
            m = s.vector(k, F(k, 4))
            self.assertEqual(m[:4], (F(1, 4),) * 4)
            self.assertEqual(sum(x * x for x in m), F(1, 2))

    def test_balanced(self):
        for g in (1, 2):
            self.assertEqual(s.boundary(2, F(7, 10), F(3, 10), g), F(1, 2))
