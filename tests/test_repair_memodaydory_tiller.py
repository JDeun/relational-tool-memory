"""Independent scalar and symmetry checks for the signed write."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_tiller as t


class Tiller(unittest.TestCase):
    def test_prior_and_probe(self):
        old, ask, post = t.closed((1, -1, 1), Q(0), True, "always")
        self.assertEqual(old, Q(4, 5))
        self.assertTrue(ask)
        self.assertEqual(post[1], Q(9 * 18 - 7, 9 * 18 + 7))

    def test_reversal(self):
        obs = (1, -1, 1)
        self.assertEqual(t.visible(obs, False), t.visible((-1, 1, -1), False))
        for signed in (False, True):
            x = t.closed(obs, Q(1, 3), signed, "selective")
            y = t.closed(obs, Q(2, 3), signed, "selective")
            self.assertEqual(x[0], -y[0])
            self.assertEqual(x[1], y[1])
            self.assertEqual(x[2][0], -y[2][1])
        self.assertEqual(t.correction(t.correction(obs)), obs)

    def test_symmetric_posterior_and_threshold_tie(self):
        _, ask, _ = t.closed((1, 1, -1), Q(9, 40), True, "selective")
        self.assertFalse(ask)
        worlds = list(t.cases(Q(2, 5)))
        for mode in t.POLICIES:
            for m, _, _ in t.direct(worlds, False, mode).values():
                self.assertEqual(m, 0)
