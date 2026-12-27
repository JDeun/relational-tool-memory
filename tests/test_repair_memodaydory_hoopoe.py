"""Analytic checks of Bayesian calibration and repeated audits."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_hoopoe as h
import rtm_repair_memodaydory_whistler as w


class SharedNoiseTests(unittest.TestCase):
    def test_one_training_error(self):
        likelihood, posterior = h.validation(1, 1)
        self.assertEqual(likelihood, w.ERRORS)
        self.assertEqual(posterior, (0, Q(1, 7), Q(2, 7), Q(4, 7)))

    def test_known_epoch_reduces_to_fixed(self):
        state = h.initial((Q(0), Q(1), Q(0), Q(0)))
        self.assertEqual(h.choose_joint(state), h.fixed(Q(1, 8)))

    def test_two_flags_are_correlated(self):
        # Under H with e in {0,1/2}, two flags occur with probability
        # E[e^2] = 1/8, twice the probability from redrawing e each time.
        state = h.initial((Q(1, 2), Q(0), Q(0), Q(1, 2)))
        once = h.branches(state, "flag")[1]
        twice = h.branches(once, "flag")[1]
        self.assertEqual(sum(row[0] for row in once), Q(1, 12))
        self.assertEqual(sum(row[0] for row in twice), Q(1, 24))
        one = h.choose_joint(state, remaining=1)
        self.assertEqual(one, w.choose(w.PRIOR, w.MENUS["both"], Q(1, 4), 1))
