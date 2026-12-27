import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_needlejawed as n


class NeedlejawedTests(unittest.TestCase):
    def test_history(self):
        weights = n.prior((3,) * 8)
        post = n.posterior(weights, (1, 1, -1))
        self.assertEqual(post[0], 3 * 49)
        self.assertEqual(sum(post), sum(weights) * 64)
        self.assertEqual(n.b.profile(post, 0), ((Q(), Q(1)),))

    def test_independent_bounds(self):
        m = Q(2, 7)
        y = n.independent(m, 0.7, 64)
        x = n.b.integrate(m, 0.7, 128)
        self.assertEqual(n.b.compare(x, y), 0)
        self.assertGreater(y.upper, y.lower)
        self.assertLess(y.upper - y.lower, 0.001)

    def test_ties(self):
        a = n.b.Score(Q(1, 2), n.b.Bounds(0.4, 0.5), ((Q(), Q(1)),))
        b = n.b.Score(Q(3, 4), n.b.Bounds(0.7, 0.71), ((Q(1, 4), Q(1)),))
        c = n.b.Score(Q(2, 3), n.b.Bounds(0.8, 0.81), ((Q(1, 8), Q(1)),))
        self.assertEqual(n.classify((a, b, c)), ("strict_paid_reversal", (1,), (2,)))
        self.assertEqual(n.classify((a, b, b))[0], "both_tied")
        self.assertEqual(n.classify((a, b, c._replace(noisy=b.noisy)))[0], "unresolved")
