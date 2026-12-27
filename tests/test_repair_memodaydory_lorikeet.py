import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_lorikeet as l


class TestLorikeet(unittest.TestCase):
    def test_posterior_uses_conditional_mass(self):
        path = {-1: (Q(3, 8), Q(1, 8)), 1: (Q(1, 8), Q(3, 8)), 0: (Q(0), Q(0))}
        self.assertEqual(l.posterior_range(path), (Q(1, 4), Q(3, 4)))

    def test_zero_is_positive(self):
        lo, hi = Q(1, 4), Q(1, 2)
        self.assertFalse(l.can_change((lo, hi), Q(1, 4), -Q(1, 4)))
        self.assertTrue(l.can_change((lo, hi), -Q(1, 4), Q(1, 4)))

    def test_perfect_information_tie(self):
        u, v = Q(1, 4), -Q(1, 4)
        p = Q(1, 8)
        bounds = {a: (Q(0), Q(1)) for a in l.PAID}
        self.assertEqual(l.perfect_gain(p, u, v), Q(1, 32))
        # At base price a perfect sample would merely tie stopping.
        self.assertEqual(
            l.screen(p, bounds, u, v, Q(1))[-1], ("correction", "reversal")
        )
        self.assertEqual(l.screen(p, bounds, u, v, Q(4))[-1], ())
        self.assertEqual(l.screen(p, bounds, u, -v, Q(1)), ((), (), ()))

    def test_omitted_action_is_not_read(self):
        paths = {"stop": {None: (Q(1, 2), Q(1, 2))}}
        self.assertEqual(l.choose(paths, (), Q(1, 4), Q(3, 4), Q(4)), ("stop", Q(3, 4)))
