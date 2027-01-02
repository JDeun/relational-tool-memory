"""Hand calculations for WHISTLER audit policies."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_whistler as w


class AuditTests(unittest.TestCase):
    def test_shared_event_mimics_accurate_source(self):
        for law in w.LAWS:
            self.assertEqual(w.ordinary(law, -1, -1), Q(25, 64))
            self.assertEqual(w.ordinary(law, 1, -1), Q(7, 64))

    def test_one_perfect_flag_that_becomes_noise(self):
        plan = w.choose(w.PRIOR, w.MENUS["both"], Q(0), 1)
        self.assertEqual(plan.action, "flag")
        self.assertEqual([node.action for node in plan.children], ["H", "L"])
        self.assertEqual(plan.value, Q(23, 45) - Q(1, 64))
        result = w.evaluate(plan, Q(1, 2))
        self.assertEqual(result["net"], Q(1, 3) - Q(1, 64))
        self.assertEqual(result["expected_uses"], {"flag": 1, "split": 0})

    def test_single_split_and_coin_flag(self):
        plan = w.choose(w.PRIOR, w.MENUS["both"], Q(1, 2), 1)
        self.assertEqual(plan.action, "split")
        self.assertEqual(plan.value, Q(5, 12) - Q(1, 32))
        self.assertEqual(w.choose(w.PRIOR, ("flag",), Q(1, 2)).action, "H")

    def test_tie_stops_and_zero_likelihood_does_not_prune(self):
        # Flag value without cost is 1/3 + 8(1-2e)/45.
        e = (1 - Q(45, 8 * 64)) / 2
        self.assertEqual(w.choose(w.PRIOR, ("flag",), e, 1).action, "H")
        self.assertEqual(w.choose((Q(0),) * 3, ("flag",), Q(0)).action, "H")
