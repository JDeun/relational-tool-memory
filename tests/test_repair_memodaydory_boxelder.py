import math
import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_boxelder as m


class HandChecks(unittest.TestCase):
    def test_known_meter(self):
        weights = m.prior((Q(1, 3), Q(0), Q(0)))
        self.assertEqual(m.profile(weights, 0), ((Q(0), Q(1)),))
        self.assertEqual(m.profile(weights, 1), ((Q(3, 4), Q(1)),))
        self.assertEqual(m.profile(weights, 3), m.profile(weights, 0))

    def test_truncated_normal_moment(self):
        a = 0.75
        mean = math.erf(a / math.sqrt(2))
        f, g = m.moments(math.tanh(a * a), a, mean)
        self.assertAlmostEqual(f, math.erf(2 * a / math.sqrt(2)) / 2)
        self.assertAlmostEqual(g, mean - f)

    def test_coarse_and_fine(self):
        a = 0.8
        x = Q(1, 3)
        low = m.integrate(x, a, 32)
        high = m.integrate(x, a, 64)
        self.assertLessEqual(low.lower, high.lower)
        self.assertGreaterEqual(low.upper, high.upper)
        self.assertGreater(high.upper, high.lower)

    def test_ignore_midpoint(self):
        def row(x, a, b):
            return m.Score(Q(x, 10), m.Bounds(a, b), ())

        scores = (
            row(6, 0.50, 0.55),
            row(8, 0.57, 0.61),
            row(7, 0.68, 0.69),
            row(6, 0.55, 0.56),
            row(6, 0.54, 0.57),
        )
        self.assertEqual(
            m.classify(scores), ("pay_to_pay", "strict_reversal", [1], [2])
        )
        self.assertEqual(m.pair_order(scores[3], scores[4]), "overlap")
        self.assertEqual(m.pair_order(scores[1], scores[2]), "strict_reversal")
