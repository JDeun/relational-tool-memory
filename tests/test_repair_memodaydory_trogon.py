"""Hand checks of shared failures, scoring and the confidence cutoff."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_trogon as t


class TestTrogon(unittest.TestCase):
    def test_one_observation(self):
        self.assertEqual(t.FAILURES, {1: Q(15, 32), -1: Q(9, 32), 0: Q(1, 4)})
        self.assertEqual(t.MEAN, Q(3, 16))
        one = t.joint(1, 1, "shared")
        self.assertEqual(one, t.joint(1, 1, "redrawn"))
        self.assertEqual(one[1], Q(283, 1024))
        self.assertEqual(t.joint(1, 1, "naive")[1], Q(25, 64))

    def test_prior_and_tie(self):
        prior = t.score([(t.PRIOR, t.PRIOR)])
        self.assertEqual(prior["accuracy"], Q(1, 2))
        self.assertEqual(prior["brier"], Q(5, 8))
        self.assertIsNone(prior["error_given_answer"])
        tie = {1: Q(1, 2), -1: Q(1, 2), 0: Q(0)}
        self.assertEqual(t.score([(t.PRIOR, tie)])["accuracy"], Q(1, 2))

    def test_cutoff_inclusive(self):
        forecast = {1: Q(4, 5), -1: Q(1, 5), 0: Q(0)}
        result = t.score([(t.PRIOR, forecast)])
        self.assertEqual(result["answered"], 1)
        self.assertEqual(result["error_given_answer"], Q(1, 2))
        self.assertEqual(t.exact(result["false_confident"]), "1/2")
