"""Small hand-computed likelihood and decision checks for HERON."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_heron as heron


class HeronTests(unittest.TestCase):
    def test_changed_includes_both_answers_wrong(self):
        row = {
            (-1, -1): Fraction(1, 2),
            (1, 1): Fraction(1, 8),
            (-1, 1): Fraction(3, 8),
        }
        score = dict.fromkeys(
            ("D", "calls", "copy_d", "joint", "hit", "changed", "fixed", "lost"),
            Fraction(),
        )
        heron.record(score, Fraction(1, 2), 1, "D", {1: (1, 1)}, (-1, -1), {1: row})
        self.assertEqual(score["copy_d"], Fraction(1, 2))
        self.assertEqual(score["changed"], Fraction(1, 2))
        self.assertEqual(score["lost"], Fraction(1, 4))
        self.assertEqual(score["fixed"], Fraction(1, 16))
        self.assertEqual(score["hit"], Fraction(5, 24))

    def test_switch_likelihood(self):
        history = (1,) * 5
        q = Fraction(1, 4)
        self.assertEqual(
            heron.likelihood(history, (-1,) * 4, q),
            Fraction(13 * 14 * 5 * 4 * 3, 32 * 16**5),
        )
        self.assertEqual(
            heron.likelihood(history, (1,) * 4, q),
            Fraction(3 * 13 * 14 * 11 * 12 * 13, 32 * 16**5),
        )

    def test_copy_repeats_even_an_erroneous_u(self):
        belief = {(1, -1, 1, -1): Fraction(1)}
        copied = heron.outcomes(belief, 1, "D", 1)
        self.assertEqual(set(copied), {1})
        self.assertEqual(copied[1][1, -1], 1)
        fresh = heron.outcomes(belief, 1, "D", 0)
        mixed = heron.outcomes(belief, 1, "D", Fraction(1, 2))
        self.assertEqual(fresh[-1][1, -1], Fraction(15, 16))
        self.assertEqual(mixed[-1][1, -1], Fraction(15, 32))
        self.assertEqual(heron.outcomes(belief, 1, "K", 1)[-1][1, -1], Fraction(3, 4))
        self.assertEqual(heron.outcomes(belief, 1, "V", 1)[1][1, -1], Fraction(3, 4))

    def test_decision_ties(self):
        belief = {(-1, 1, 1, 1): Fraction(1)}
        self.assertEqual(heron.decide("force", belief, 1, 1), ("D", {1: (-1, 1)}))
        self.assertEqual(
            heron.decide("adaptive", belief, 1, 1), ("none", {None: (-1, 1)})
        )
        self.assertEqual(
            heron.best_pair(dict.fromkeys(heron.PAIRS, Fraction(1, 4))), (-1, -1)
        )

    def test_hidden_and_fresh_cannot_use_link(self):
        belief = {(-1, 1, 1, 1): Fraction(3, 4), (1, 1, 1, 1): Fraction(1, 4)}
        # For U=+1, a positive D still favors X=-1 under the mixture.
        for link in (0, 1):
            self.assertEqual(
                heron.decide("hidden", belief, 1, link), ("none", {None: (-1, 1)})
            )
            self.assertEqual(
                heron.decide("fresh", belief, 1, link), ("D", {-1: (-1, 1), 1: (1, 1)})
            )
