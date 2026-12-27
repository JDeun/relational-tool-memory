"""Hand checks of shared rates and strict decision witnesses."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_weebill as b


class RateTests(unittest.TestCase):
    def test_one_audit_identical(self):
        for rates in b.WORLDS.values():
            state = b.initial(rates)
            best = b.optimize(state, 1, Q(2))
            self.assertEqual(best.action, "flag")
            self.assertEqual(best.value, Q(19, 45) - Q(1, 32))
            self.assertEqual(b.metrics(best, state, Q(2))["net"], best.value)

    def test_repeated_flags_have_distinct_mass(self):
        for name, mass in (("fixed", Q(1, 48)), ("mixed", Q(1, 24))):
            current = b.initial(b.WORLDS[name])
            for _ in range(2):
                current = b.branches(current, "flag")[1]
            self.assertEqual(b.marginal(current)[0], mass)

    def test_stop_at_zero_budget_and_a_costly_mistake(self):
        state = b.initial(b.WORLDS["fixed"])
        stop = b.optimize(state, 0, Q(1))
        self.assertEqual(stop.action, "H")
        self.assertIsNone(b.witness(stop, state, 0, Q(1)))
        loss = b.witness(stop, state, 1, Q(1))
        self.assertEqual(loss["path"], [])
        self.assertEqual(loss["conditional_loss"], Q(4, 45) - Q(1, 64))
