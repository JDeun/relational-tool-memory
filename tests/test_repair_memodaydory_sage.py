"""Small hand calculations for the agreement-only cause test."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_sage as sage


class SageTest(unittest.TestCase):
    def test_passive_paths_match(self):
        self.assertTrue(sage.passive_identical())

    def test_no_sharing(self):
        # F*G is positive with probability 226/256. U == D iff E == F*G.
        same = Fraction(12 * 226 + 4 * 30, 16**3)
        self.assertEqual(sage.agreement_probabilities(Fraction(0)), (same, same))
        self.assertEqual(sage.binomial_error(2, same, same), Fraction(1, 2))

    def test_forced_link_still_allows_fresh_noise(self):
        # The independent branch has weight 1/4 and agreement rate 177/256.
        probs = sage.agreement_probabilities(Fraction(1))
        self.assertEqual(probs, (Fraction(897, 1024), Fraction(225, 1024)))
        self.assertEqual(sage.binomial_error(1, *probs), Fraction(11, 64))

    def test_hidden_link_mixes_before_counting(self):
        # Half linked, half unlinked. Unlinked agreement is 708/1024.
        self.assertEqual(
            sage.agreement_probabilities(Fraction(1, 2)),
            (Fraction(897 + 708, 2048), Fraction(225 + 708, 2048)),
        )

    def test_binomial_multiplicity_and_ties(self):
        # With two trials the split vote is a tie. With three, majority wins.
        p = Fraction(3, 4)
        self.assertEqual(sage.binomial_error(2, p, 1 - p), Fraction(1, 4))
        self.assertEqual(sage.binomial_error(3, p, 1 - p), Fraction(5, 32))
