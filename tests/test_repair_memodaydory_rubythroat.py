"""Hand checks for RUBYTHROAT's sufficient count and the purchase boundary."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_rubythroat as r


class TestRubythroat(unittest.TestCase):
    def test_triple_negative_occurs_in_independent_population(self):
        self.assertEqual(r.probability(Q(0), -1, -1, -1), Q(1, 64))
        self.assertEqual(r.probability(Q(1, 4), -1, -1, -1), Q(67, 256))
        self.assertEqual(r.positive_pair(Q(1, 4)), Q(37, 64))

    def test_sufficient_count(self):
        self.assertEqual(r.predictive_rate((1, 1, 1, 1)), Q(21, 256))
        self.assertEqual(r.likelihoods(2, 1)[0], Q(7, 16) * Q(9, 16))
        self.assertEqual(r.predictive_rate((0, 0, 0, 1)), Q(1, 4))

    def test_tie_skips_test(self):
        # At 1/17 the predictive probability of --- given CE=EK=+1 is 5/32.
        # Following a report gives 28/32 vs 27/32 without it. Cost is 1/32.
        self.assertEqual(r.decide(Q(1, 17), 1, 1), (False, (1, 1)))
        self.assertEqual(r.decide(Q(1, 16), 1, 1), (True, (1, -1)))

    def test_opposite_product_signs(self):
        # With CE positive, EK negative the K report estimates -C.
        self.assertEqual(r.decide(Q(0), 1, -1), (True, (-1, 1)))

    def test_conditioning_reweights_rates(self):
        # Only successes from the independent population count in this example.
        rows = {
            str(t): {"example": {"triple": Q(t == 0), "accuracy": Q(t == 0)}}
            for t in r.RATES
        }
        result = r.mixture(rows)["example"]
        self.assertEqual(result["accuracy"], Q(1, 4))
        self.assertEqual(result["triple"], Q(64, 256 + 63 * 21))
