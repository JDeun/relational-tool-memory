"""Hand-size reference cases for the SHEATHBILL filter."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sheathbill as s


class TestSheathbill(unittest.TestCase):
    def test_static_likelihood(self):
        joint = s.forward((1, 1), Q(0))
        self.assertEqual(joint, tuple(Q(n, 512) for n in (135, 9, 27, 5)))
        self.assertEqual(s.decide(joint), (0, True, Q(9, 11)))

    def test_recent_prior_and_independent_step(self):
        initial = s.prior(Q(1, 4), 7)
        self.assertEqual(sum(initial[:2]), Q(129, 256))
        self.assertEqual(sum(initial), 1)
        for sign in s.SIGNS:
            row = s.predictions((sign, 1, -1, -1), Q(1, 2))
            self.assertEqual(row["recent"], (1, True, Q(1, 2)))
            self.assertEqual(row["filter"], row["recent"])

    def test_last_pair_change_is_only_in_score(self):
        # Check P(y=++-, C alone flipped at 1→2, final state) by summing
        # over paths with the second hidden state fixed to (-c,e).
        h = Q(1, 4)
        actual = s.split((1, 1, -1), h)
        expected = [Q(0)] * 4
        for c, e in s.STATES:
            first = (4 + 2 * c) * (4 + 2 * e) * (4 + c * e)
            for j, (u, v) in enumerate(s.STATES):
                transition = (3 if u == -c else 1) * (3 if v == e else 1)
                expected[j] += Q(
                    first * 3 * (2 + e) * transition * (4 - u * v),
                    8**3 * 16 * 4 * 16 * 8,
                )
        self.assertEqual(actual["c_only"], tuple(expected))
        self.assertEqual(s.split((1, 1, -1), Q(0))["one"], (0, 0, 0, 0))

    def test_tie_and_brier(self):
        masses = (Q(1, 8),) * 4
        action = s.decide(masses)
        self.assertEqual(action, (0, True, Q(1, 2)))
        self.assertEqual(
            s.performance(action, masses),
            {"pair": Q(1, 8), "c": Q(1, 4), "brier": Q(1, 8)},
        )
