"""Small reference cases for WATERTHRUSH."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_waterthrush as w


class TestWaterthrush(unittest.TestCase):
    def test_agreement(self):
        # For positive CE and EK readings, summing over K gives unnormalized
        # law weights 270, 18, 30, 18 over 1024. The other three signs are fair.
        no, yes = w.values(w.joint((1, 1, 1, 1, 1)))
        self.assertEqual(no.mass, Q(336, 8192))
        self.assertEqual(no.pair, Q(270, 8192))
        self.assertEqual(no.accuracy, no.mass * Q(7, 8))
        self.assertEqual(yes.accuracy, no.accuracy)

    def test_distinct_commands(self):
        # For the same two law readings, P(C=+) = 6/7. Given H positive,
        # P(second wins)= (6/7)(3/4)+(1/7)(1/4) = 19/28.
        no, _ = w.values(w.joint((1, 1, 1, -1, 1)))
        self.assertEqual(no.accuracy / no.mass, Q(1, 8) + Q(3, 4) * Q(19, 28))

    def test_expected_gain_and_ties(self):
        no = w.Scores(Q(1, 4), Q(1, 8), Q(1, 8))
        yes = w.Scores(Q(1, 4), Q(5, 32), Q(3, 16))
        self.assertEqual(
            w.actions(no, yes, Q(1, 8)),
            {"never": False, "always": True, "identify": False, "answer": True},
        )

    def test_maximize_after_integrating_unseen_reply(self):
        cases = {1: {((1, 1), 1): Q(1, 4)}, -1: {((1, 1), -1): Q(3, 4)}}
        no, yes = w.values(cases)
        self.assertEqual(no, (1, 1, Q(3, 4)))
        self.assertEqual(yes, (1, 1, 1))
