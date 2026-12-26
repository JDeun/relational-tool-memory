import unittest
from fractions import Fraction as F

import rtm_repair_vote_plan as plan


class SequentialTests(unittest.TestCase):
    def choose(self, answers, q, layout=0):
        bought = []

        def read(i):
            bought.append(i)
            return answers[i]

        prob = plan.decide("adaptive", plan.SOURCES[layout], q, read)
        return prob, bought

    def test_no_access_after_stopping(self):
        for layout in range(2):
            self.assertEqual(self.choose([], F(1, 2), layout), (F(1, 2), []))
            self.assertEqual(self.choose([True], F(0), layout), (1, [0]))

    def test_disagreement(self):
        self.assertEqual(
            self.choose([True, False, False], F(1, 10)), (F(1, 10), [0, 1, 2])
        )
        self.assertEqual(self.choose([True, True], F(1, 10)), (F(81, 82), [0, 1]))

    def test_shared_error(self):
        self.assertEqual(self.choose([False], F(1, 4), 1), (F(1, 4), [0]))
        self.assertEqual(
            plan.decide("source", (0, 0, 1), F(1, 10), [True, None, False].__getitem__),
            F(1, 2),
        )

    def test_equal_cost_stops(self):
        self.assertEqual(plan.policy(F(46, 100), 1, 0, 0), (F(1, 2), False))
        self.assertEqual(plan.policy(F(45, 100), 1, 0, 0), (F(49, 100), True))
        self.assertEqual(plan.posterior(0, 1, 1), F(1, 2))
