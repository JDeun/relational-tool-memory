"""Hand-sized checks of posterior updates and single-charge planning."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_izar as i


class IzarTest(unittest.TestCase):
    def test_update(self):
        self.assertEqual(
            i.branches(1, 1, "U"), ((Q(95, 100), 49, 46), (Q(5, 100), 1, 4))
        )
        self.assertEqual(
            i.branches(1, 1, "D"), ((Q(77, 100), 37, 40), (Q(23, 100), 13, 10))
        )

    def test_u_tie(self):
        plan = i.policy(i.classifier, cost=Q(0))(1)
        self.assertEqual(plan.first, "U")
        self.assertEqual(plan.payoff, Q(53, 100))

    def test_stop_tie(self):
        plan = i.policy(i.classifier, cost=Q(3, 100))(1)
        self.assertEqual(plan.first, "stop")
        self.assertEqual(plan.tests, 0)

    def test_one_charge(self):
        plan = i.policy(i.classifier, uses=2, cost=Q(4, 100))(1)
        self.assertEqual(plan.payoff, Q(102, 100))

    def test_count_d(self):
        plan = i.policy(i.classifier, cost=Q(0), choices="D", allow_stop=False)(2)
        self.assertEqual(plan.d_tests, 2)
        # On the two positive reports choose R, otherwise P.
        self.assertEqual(plan.payoff, Q(40**2 + 50**2 - 37**2, 2 * 50**2))

    def test_no_probes(self):
        plan = i.policy(i.classifier, uses=10)(0, 2, 3)
        self.assertEqual(plan, ("stop", 6, 0, 0))
