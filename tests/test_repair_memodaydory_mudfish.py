import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_mudfish as m


class DeviceChecks(unittest.TestCase):
    def test_disagreement_probability(self):
        weights = m.prior(Q(1, 3))
        plus, post = m.observe(weights, 0, 1)
        minus, _ = m.observe(post, 0, -1)
        self.assertEqual(plus, Q(1, 2))
        self.assertEqual(minus, Q(7, 32))

    def test_same_device_confidence(self):
        q = Q(1, 3)
        row = m.confidence(q)
        self.assertEqual(row["same_device"], Q(687, 1032))
        self.assertGreater(row["overstatement"], 0)

    def test_fixed_budget(self):
        weights = m.prior(Q(1, 5))
        plan = m.fixed(weights, (0, 0, 1))
        self.assertEqual(plan.calls, 2 + Q(7, 32))
        m.verify(plan, weights)

    def test_high_price_and_positive_tie(self):
        plan = m.solve(m.prior(Q(1, 3)), 2, Q(1), 2)
        self.assertEqual(plan.action, m.STOP)
        self.assertEqual(plan.answer, 1)
