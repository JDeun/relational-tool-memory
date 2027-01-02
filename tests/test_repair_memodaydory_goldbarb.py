import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_goldbarb as m


class SmallChecks(unittest.TestCase):
    def test_cdf(self):
        self.assertEqual(m.cdf(0), 0.5)
        self.assertEqual(m.magnitude_cdf(-1, 2), 0.0)
        self.assertEqual(m.magnitude_cdf(1, 2), 1.0)
        self.assertAlmostEqual(m.cdf(0.7) + m.cdf(-0.7), 1)

    def test_nested_brackets(self):
        w = Q(3, 5)
        low = m.bracket(w, 0.8, 48)
        high = m.bracket(w, 0.8, 96)
        self.assertLessEqual(low.lower, high.lower)
        self.assertGreaterEqual(low.upper, high.upper)
        self.assertAlmostEqual(high.upper - high.lower, 1 / 96)
        self.assertEqual(high, m.bracket(1 - w, 0.8, 96))

    def test_auxiliary_update(self):
        self.assertEqual(
            list(m.branches(Q(1, 3))), [(Q(5, 8), Q(13, 15)), (Q(3, 8), Q(5, 9))]
        )
        toy = m.case(Q(1, 3), 0.85, 32, Q(1, 7))
        self.assertEqual(toy["modes"]["noiseless"]["decision"], "stop")

    def test_unresolved(self):
        self.assertEqual(m.decision(m.Bounds(0.08, 0.12), 0.1), "unresolved")
        self.assertEqual(m.decision(m.Bounds(0.08, 0.1), 0.1), "stop")
