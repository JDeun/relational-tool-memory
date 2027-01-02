import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_snowfinch as s


class TestSnowfinch(unittest.TestCase):
    def test_perfect_execution(self):
        ordinary, forced = s.signature(1, 1, Q(1), "retain", "b_h")
        self.assertEqual(ordinary, tuple(Q(i, 16) for i in (5, 3, 3, 5)))
        self.assertEqual(forced, tuple(Q(i, 8) for i in (3, 3, 1, 1)))

    def test_ignored_request(self):
        ordinary, request = s.signature(-1, 1, Q(0), "retain", "b_h")
        self.assertEqual(ordinary, request)
        self.assertEqual(ordinary[0], Q(3, 16))
        # Even when the natural source is +, execution is always absent.
        self.assertEqual(
            s.signature(-1, 1, Q(0), "retain", "b_success")[1], (0, Q(1, 2), 0, Q(1, 2))
        )

    def test_complementary_failure_rates(self):
        left = (1, -1, Q(1, 4), "opposite")
        right = (-1, 1, Q(3, 4), "opposite")
        self.assertEqual(s.signature(*left, "b_h"), s.signature(*right, "b_h"))
        self.assertEqual(s.signature(*left, "b")[1][0], Q(5, 8))
        self.assertNotEqual(
            s.signature(*left, "b_report"), s.signature(*right, "b_report")
        )

    def test_report_correlation_when_both_marginals_are_fair(self):
        _, request = s.signature(1, 1, Q(1, 2), "opposite", "b_report")
        self.assertEqual(request, tuple(Q(i, 16) for i in (5, 3, 3, 5)))

    def test_only_natural_evidence(self):
        # From CE alone the best masses are 9/16 when equal and 3/16 otherwise.
        single = s.summarize("retain", "b", (Q(0),))
        self.assertEqual(single["classes"], 2)
        self.assertEqual(single["pair_ceiling"], Q(3, 4))
        self.assertEqual(single["ambiguous_mass"], 1)
