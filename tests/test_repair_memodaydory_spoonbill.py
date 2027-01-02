"""Hand-computed SPOONBILL checks, without running the study."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_spoonbill as s


class CostTests(unittest.TestCase):
    def test_threshold_is_strict_for_both_orientations(self):
        self.assertFalse(s.decision(2, 0, 4, 1, 1))
        self.assertFalse(s.decision(2, 4, 0, 1, 1))
        self.assertTrue(s.decision(2, 0, 4, 1, 2))
        self.assertFalse(s.decision(2, 4, 0, 1, 2))
        self.assertTrue(s.reference(2, 4, 0, 1, 0))

    def test_no_first_read(self):
        for u, v in ((0, 2), (2, 2), (4, 3)):
            p = s.schedule(5, u, v, 1)
            self.assertTrue(p.free)
            self.assertEqual(p.wrong, 0)
            self.assertEqual(s.expected(p, ((6, 1, 1), (1, 6, 1)), (1, 4)), (0, 0))
        self.assertFalse(s.schedule(5, 2, 4, 1).free)

    def test_prior_asymmetry(self):
        first_a, first_b = (s.schedule(2, 0, 4, i) for i in (0, 1))
        self.assertEqual(first_a.stops, (True, False, True))
        self.assertEqual(first_b.stops, (False, False, False))
        self.assertEqual(first_a.wrong + first_b.wrong, 0)
        uniform = ((1, 1, 1), (1, 1, 1))
        self.assertEqual(
            s.expected(first_a, uniform, (2, 1)), (Fraction(2, 3), Fraction(7, 3))
        )
        self.assertEqual(s.expected(first_b, uniform, (2, 1)), (0, 3))
        self.assertEqual(s.schedule(6, 0, 4, 1).stops, first_a.stops)

    def test_equal_scores_and_distinct_read_costs(self):
        self.assertEqual(set(s.choices(4, (1, 1), (0, 0)).values()), {0, 1})
        chosen = s.choices(4, (1, 1), (Fraction(1, 4), Fraction(1, 4)))
        self.assertEqual([k for k in chosen if chosen[k]], ["firstB"])
        chosen = s.choices(6, (1, 4), (Fraction(1, 8), Fraction(1, 2)))
        self.assertEqual(chosen["likely"], 1)
        self.assertEqual(chosen["cheap"], 0)
        self.assertEqual(chosen["sourcePerCost"], 0)
        self.assertEqual(chosen["stopPerCost"], 0)

    def test_weighted_regret(self):
        # At q=1/2 a zero first reading certifies a negative answer.
        # Paying two for the low-biased B is better than paying one for A.
        plans = [s.schedule(4, 0, 4, i) for i in (0, 1)]
        masses = ((1, 1, 6), (6, 1, 1))
        rates, prices = zip(
            *(s.expected(p, masses, (1, 2)) for p in plans), strict=True
        )
        self.assertEqual(rates, (Fraction(1, 8), Fraction(3, 4)))
        self.assertEqual(prices, (Fraction(11, 4), Fraction(9, 4)))
        chosen = s.choices(4, (1, 2), rates)
        self.assertEqual(chosen["stopPerCost"], 1)
        self.assertEqual(chosen["cheap"], 0)
        group = s.new_group()
        examples = {}
        s.record(group, examples, plans, chosen, prices, {})
        self.assertEqual(group["policies"]["cheap"]["maxRegret"], Fraction(1, 2))
        self.assertEqual(group["policies"]["stopPerCost"]["worse"], 0)
        self.assertEqual(examples["cheap"]["optimal"], "B")
        self.assertEqual(group["predictionsPerMethod"], 9)
        # Reversing the endpoints makes two the certifying code instead.
        self.assertEqual(s.schedule(4, 4, 0, 0).stops, (False, False, True))


if __name__ == "__main__":
    unittest.main()
