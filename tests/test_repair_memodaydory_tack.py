"""Small off-grid checks of the conservative rule and activation test."""

import unittest
from fractions import Fraction as F
from math import comb
from unittest.mock import patch

import rtm_repair_memodaydory_tack as tack


class Tack(unittest.TestCase):
    def test_fixed_assumption_matches_vane_at_its_own_rate(self):
        r = F(2, 3)
        for flip in (False, True):
            expected = {"accuracyGain": F(0), "callsSaved": F(0)}
            signals = tack.vane.buoy.DELTAS
            for d in signals:
                scores = tack.vane.exact(d, 2, r, flip)
                base, rule = scores["reset"], scores["conservative"]
                expected["accuracyGain"] += (rule["accuracy"] - base["accuracy"]) / len(
                    signals
                )
                expected["callsSaved"] += (base["calls"] - rule["calls"]) / len(signals)
            self.assertEqual(tack.exact(2, r, r, flip), expected)

    def test_misspecification_with_handmade_endpoints(self):
        assumed = F(2, 3)
        handmade = ((F(-1, 4), F(1, 5)), (F(1, 8), F(1, 10)))
        with patch.object(tack, "_endpoints", return_value=handmade) as integrate:
            self.assertEqual(tack.boundary(2, assumed, True), F(2, 3))
            self.assertEqual(
                tack.exact(2, assumed, F(1, 3), True),
                {"accuracyGain": F(-1, 8), "callsSaved": F(1, 6)},
            )
            integrate.assert_called_with(2, assumed, True)

    def test_integer_tails(self):
        for p in (F(0), F(1, 3), F(2, 3), F(1)):
            m = 5
            tails = [
                sum(
                    (comb(m, i) * p**i * (1 - p) ** (m - i) for i in range(k, m + 1)),
                    F(0),
                )
                for k in range(m + 2)
            ]
            for k, expected in enumerate(tails):
                self.assertEqual(tack.power(m, k, p), expected)
            self.assertEqual(
                tack.cutoff(m, p), next(k for k, x in enumerate(tails) if x <= F(1, 40))
            )

    def test_cutoff_tie_and_no_rejection(self):
        self.assertEqual(tack.cutoff(1, F(1, 40)), 1)
        self.assertEqual(tack.cutoff(1, F(1, 39)), 2)
        self.assertEqual(tack.power(1, 2, F(1)), 0)

    def test_invalid(self):
        for arg in (-1, 0.5, F(3, 2)):
            with self.assertRaises(ValueError):
                tack.cutoff(2, arg)
            with self.assertRaises(ValueError):
                tack.exact(2, F(2, 3), arg)
        with self.assertRaises(ValueError):
            tack.power(2, 4, F(1, 3))
