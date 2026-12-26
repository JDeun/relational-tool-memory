"""BELAY decoder hand cases. No full order-channel sweep."""

import unittest
from collections import Counter

import rtm_repair_memodaydory_belay as belay


class BelayTest(unittest.TestCase):
    def test_same_totals_opposite_bindings(self):
        first = belay.encode("pooled", 1, 1, -1, 1)
        second = belay.encode("pooled", 1, -1, 1, 1)
        self.assertEqual(first, second)
        self.assertEqual(belay.decode("pooled", first, 1, "keep"), 1)
        self.assertEqual(belay.decode("pooled", first, -1, "keep"), -1)

    def test_wrong_role_observation(self):
        # B appears first, but the order reader reports A first.
        raw = (-1, 1, -1, 1)
        bound = belay.encode("boundProduct", *raw)
        noisy = belay.encode("readProduct", *raw)
        slots = belay.encode("slots", *raw)
        self.assertEqual(belay.decode("boundProduct", bound, 1, "keep"), -1)
        self.assertEqual(belay.decode("readProduct", noisy, 1, "keep"), 1)
        self.assertEqual(belay.decode("slots", slots, 1, "keep"), 1)
        self.assertEqual(belay.decode("slots", slots, -1, "invert"), 1)
        self.assertEqual(belay.decode("slots", slots, -1, "forcePlus"), 1)
        self.assertEqual(belay.decode("readProduct", noisy, 1, "forceMinus"), -1)

    def test_missing_not_inverted(self):
        self.assertEqual(belay.channel(-1, None), ((None, 8),))
        self.assertEqual(belay.channel(-1, 1), ((-1, 7), (1, 1)))
        self.assertEqual(belay.decode("slots", (-1, 1, None), 1, "keep"), -1)

    def test_shared_wrong_switch(self):
        cell = belay._counts()
        belay._measure(cell, (-1, 1), (1, -1), 3)
        self.assertEqual((cell["matched"], cell["both"], cell["bothWrong"]), (3, 0, 3))
        self.assertEqual((cell["fixedForB"], cell["lostForB"]), (0, 3))

    def test_upper_counts(self):
        cells = {"one": Counter({-1: 7, 1: 2}), "two": Counter({1: 3, -1: 3})}
        self.assertEqual(belay._maximum(cells), 10)
        with self.assertRaises(ArithmeticError):
            belay._normalize({"hits": 1})
