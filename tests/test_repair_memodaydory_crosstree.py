"""Hand checks for CROSSTREE conditional probabilities, without a budget sweep."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_crosstree as s


class Crosstree(unittest.TestCase):
    def test_compression(self):
        low, ambiguous, high = s.observations(2)
        self.assertEqual(low, (F(8, 9), 0))
        self.assertEqual(ambiguous, (F(1, 9), F(4, 9)))
        self.assertEqual(high, (0, F(5, 9)))

    def test_hidden_pair(self):
        low, ambiguous, high = s.observations(1)
        self.assertEqual(s.pair_likelihood(low, high, F(1, 4)), F(1, 12))
        self.assertEqual(s.pair_likelihood(ambiguous, ambiguous, F(1, 4)), F(17, 72))
        self.assertEqual(s.pair_likelihood(ambiguous, ambiguous, F(3, 4)), F(19, 72))
        self.assertEqual(s.predicted_rate(F(19, 17)), F(37, 72))

    def test_likelihood_product(self):
        # Two exact match indicators under rates 1/4 and 3/4.
        law = {F(3): F(1, 4), F(1, 3): F(3, 4)}
        self.assertEqual(
            s.combine(law, 2), {F(9): F(1, 16), F(1): F(3, 8), F(1, 9): F(9, 16)}
        )
        self.assertEqual(
            s.counted(2, F(1, 4)),
            {F(7, 10): F(1, 16), F(1, 2): F(3, 8), F(3, 10): F(9, 16)},
        )

    def test_source_ambiguity(self):
        obs = s.sources("one")[1]
        self.assertEqual(s.target_probability(F(3, 4), obs), F(7, 12))
        self.assertEqual(s.target_probability(F(1, 4), obs), F(5, 12))
        self.assertEqual(s.target_probability(F(3, 4), s.sources("known")[1]), F(3, 4))

    def test_ties(self):
        self.assertTrue(s.action(F(1, 2), 0).before)
        # z / 9 = cost would be outside this branch of the piecewise gain.
        # The middle branch (4z - 1) / 9 reaches 1/24 at z=11/32.
        d = s.action(F(11, 32), 0)
        self.assertFalse(d.probe)
        self.assertEqual(d.after, (True,) * 4)
