"""Artificial decisions and probability checks for the event audit."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_jaguar as j


class EventAudit(unittest.TestCase):
    def test_fixed_state(self):
        # State (+,-,+) gives signal numerators 6, -6, -5, 5.
        self.assertEqual(j.weight((1, -1, 1), (1, 1, -1, -1)), 14 * 2 * 13 * 3)
        self.assertEqual(sum(j.weight((-1, 1, 1), o) for o in j.OBSERVATIONS), 16**4)

    def test_count_ties_and_order(self):
        guesses = j.direct([[0, 0, 0, 0]] * 16)
        self.assertEqual(guesses, ("0" * 28 + "1" * 4) * 16)
        focused = j.direct([[8, 0, 0, 0]] * 16)
        self.assertEqual(focused, ("0" * 16 + "1" * 16) * 16)
        with self.assertRaises(ValueError):
            j.direct([[1, -1, 2, 3]] * 16)

    def test_frozen_mismatch(self):
        blank = {name: {"codes": "0" * 512} for name in j.METHODS}
        with self.assertRaises(ArithmeticError):
            j.frozen({seed: blank for seed in j.SEEDS}, "1" * 512, "0" * 512)

    def test_dropping_entire_observation(self):
        # Improvements at one observation have mass 3, losses at another have mass 1.
        cases = ((0, 0, 3, "1" * 32), (1, 1, 1, "0" * 32))
        result = j.paired({"seed": "1" * 64}, {"seed": "0" * 64}, cases)
        self.assertEqual(Fraction(result["mean"]), Fraction(1, 2))
        self.assertEqual(result["fixes"], "3/4")
        self.assertEqual(result["losses"], "1/4")
        self.assertEqual(result["state_losses"], [1])
        self.assertEqual(result["min_drop"], "-1")
        self.assertEqual(result["drop"][:2], ["-1", "1"])

    def test_neutral_label_balance(self):
        cases = tuple(j.law())
        result = j.tally({"synthetic": "0" * j.ROWS}, cases)
        self.assertEqual(result["accuracy"], "1/2")
        self.assertEqual(result["states"], ["1/2"] * 8)
