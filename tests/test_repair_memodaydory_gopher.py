import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_gopher as g


class Audit(unittest.TestCase):
    def test_binomial_numerators(self):
        # At p=1/3 the four masses are 8, 12, 6, 1 over 27.
        self.assertEqual(
            list(g.tails(3, Q(1, 3))), [(4, 0), (3, 1), (2, 7), (1, 19), (0, 27)]
        )
        self.assertEqual(list(g.tails(2, 0)), [(3, 0), (2, 0), (1, 0), (0, 1)])
        self.assertEqual(list(g.tails(2, 1)), [(3, 0), (2, 1), (1, 1), (0, 1)])

    def test_inclusive_exact_level_and_unreachable(self):
        self.assertEqual(g.critical(2, Q(1, 10), Q(1, 100)), (2, Q(1, 100), Q(19, 100)))
        self.assertEqual(g.critical(2, Q(1, 2)), (3, 0, Q(1, 4)))

    def test_equal_cutoffs_skip_middle_stage(self):
        rows = g.probabilities(3, Q(1, 3), {"a": (2, 3), "b": (2, 2), "c": (4, 4)})
        self.assertEqual(rows["a"], (Q(20, 27), Q(6, 27), Q(1, 27)))
        self.assertEqual(rows["b"], (Q(20, 27), 0, Q(7, 27)))
        self.assertEqual(rows["c"], (1, 0, 0))

    def test_negative_branch_fee(self):
        # At freshness 2/3 each ordered disagreement gains 3/1024.
        base, some, all_signs = g.operating(Q(2, 3))
        self.assertEqual(some - base, Q(81, 32768))
        self.assertEqual(all_signs - base, Q(79, 16384))
        row = g.performance((Q(0), Q(1), Q(0)), Q(2, 3), Q(1, 8))
        self.assertEqual(row["expected_resets"], "0.40625")
        self.assertEqual(row["events_to_match"], 51)
        self.assertEqual(row["oracle_stage"], 2)

    def test_break_even(self):
        self.assertEqual(g.amortize(Q(1, 25), Q(1, 5)), (5, 6))
        self.assertEqual(g.amortize(Q(2, 25), Q(1, 5)), (3, 3))
        self.assertEqual(g.amortize(0, 0), (1, None))
        self.assertEqual(g.amortize(Q(-1, 8), Q(1)), (None, None))

    def test_tiny_probability_is_not_zero(self):
        self.assertEqual(g.decimal(Q(1, 10**5000)), "1E-5000")
