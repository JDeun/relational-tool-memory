import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_hake as h


class Moments(unittest.TestCase):
    def test_one_step_tie(self):
        initial = h.independent([Q(1, 3)], [Q(1)])
        expected = h.Values(Q(1, 2), Q(1, 2))
        self.assertEqual(h.explicit(initial, 1, Q(1, 4)), expected)
        self.assertEqual(h.truncated(*h.moments(initial, 1), Q(1, 4)), expected)
        self.assertEqual(expected.action, "skip")

    def test_rate_sign_dependence(self):
        prior = ((Q(1, 3), Q(1, 5), Q(1, 10)), (Q(2, 3), Q(1, 10), Q(3, 5)))
        c, s = h.moments(prior, 3)
        self.assertEqual(s[0], Q(2, 5))
        self.assertEqual(s[1], Q(3, 10))
        for fee in (Q(1, 12), Q(1, 3)):
            self.assertEqual(h.explicit(prior, 3, fee), h.truncated(c, s, fee))

    def test_unnormalized_branch(self):
        self.assertEqual(
            h.explicit(((Q(0), Q(1, 3), Q(0)),), 1, Q(1, 8)),
            h.Values(Q(1, 3), Q(7, 24)),
        )

    def test_no_decay_bound(self):
        self.assertEqual(h.later_cap(Q(1), 5), Q(1))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            h.parity(1)
        with self.assertRaises(ValueError):
            h.independent([Q(1)], [Q(1, 2)])
        with self.assertRaises(ValueError):
            h.truncated((Q(1),), (), Q(0))
