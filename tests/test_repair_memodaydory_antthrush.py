"""Hand checks of the observation channel and ID removal."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_antthrush as a


class TestAntthrush(unittest.TestCase):
    def test_sign_law(self):
        self.assertEqual(Q(a.event(1, True)[1, 1], a.DENOM), Q(25, 64))
        self.assertEqual(Q(a.event(-1, True)[1, 1], a.DENOM), Q(7, 64))
        self.assertEqual(set(a.event(-1, False).values()), {a.DENOM // 4})

    def test_null_and_singleton(self):
        self.assertEqual(a.compare(0)["counts"], Q(1, 2))
        one = a.compare(1)
        self.assertEqual(one["linked"], Q(25, 32))
        self.assertEqual(one["counts"], one["linked"])
        self.assertEqual(one["cov_negative"], -Q(9, 64))

    def test_ambiguous_two_pair_cell(self):
        # Two orderings of ++/-- and two of +-/-+ collapse to one tied cell.
        law = a.totals(2, a.event(1, True))
        self.assertEqual(Q(law[1, 1], a.DENOM**2), 2 * Q(25**2 + 7**2, 64**2))
        self.assertEqual(a.covariance(law), Q(9, 32))
