"""No fitted data, external calls or model weights are required."""

import unittest
from fractions import Fraction as F

from probe_choice import call, execute, posterior, trees


class ProbeTest(unittest.TestCase):
    def test_gate(self):
        for m in (0, 1):
            self.assertEqual(call(m, 1, 0, m), 0)
            self.assertEqual(call(m, 1, 1, m), 1)
            self.assertEqual(call(m, 0, 0, 1 - m), 0)

    def test_condition(self):
        self.assertEqual(posterior(0, F(1)), {(0, 1): F(1)})
        self.assertEqual(
            posterior(1, F(3, 4)), {(0, 0): F(1, 5), (0, 1): F(1, 5), (1, 1): F(3, 5)}
        )

    def test_count(self):
        policies = list(trees(("X", "Y")))
        self.assertEqual(len(set(policies)), 74)
        self.assertEqual(len(policies), 74)

    def test_branch(self):
        policy = ("X", ("Y", 1, 0), 1)
        cost = {"X": F(1, 16), "Y": F(1, 2)}
        net, answer, steps = execute(policy, 1, 0, 0, 1, cost)
        self.assertEqual((net, answer, len(steps)), (F(15, 16), 1, 1))
        net, answer, steps = execute(policy, 0, 1, 0, 1, cost)
        self.assertEqual((net, answer, len(steps)), (F(7, 16), 0, 2))
