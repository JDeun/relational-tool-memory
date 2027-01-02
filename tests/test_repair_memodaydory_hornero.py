"""Small hand checks of observational equivalence and MAP mass."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_hornero as h


class TestHornero(unittest.TestCase):
    def test_probabilities(self):
        self.assertEqual(
            h.positive((-1, -1, 1, 1), "NEGLV"),
            (Q(25, 32), Q(7, 32), Q(25, 32), Q(25, 32), Q(7, 32)),
        )

    def test_disconnected(self):
        left = (1, -1, 1, 0)
        right = (0, -1, 1, 0)
        self.assertEqual(h.positive(left, "NEGL"), h.positive(right, "NEGL"))
        self.assertNotEqual(h.positive(left, "V"), h.positive(right, "V"))

    def test_grouped_mass(self):
        cell = [(1, 1, 1, 0), (1, -1, 1, 0), (-1, 1, 1, 0)]
        self.assertEqual(h.best_mass(cell, None), 18)
        self.assertEqual(h.best_mass(cell, 0), 24)
        self.assertEqual(h.best_mass(cell, 1), 27)

    def test_inclusion(self):
        fake = {s: {"C": int(s != "")} for s in ("", "N", "EG", "NEG")}
        self.assertEqual(h.minimal(fake, "C"), ["N", "EG"])
