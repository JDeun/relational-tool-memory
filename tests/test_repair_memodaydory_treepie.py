import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_treepie as t


class TestTreepie(unittest.TestCase):
    def test_marginal(self):
        self.assertEqual(t.jitter(Q(1, 16)), Q(1, 14))
        self.assertEqual(t.masses(1, 1, Q(1, 16)), (Q(27, 224), Q(7, 224)))

    def test_fully_shared_error(self):
        f = Q(1, 8)
        self.assertEqual(t.masses(2, 1, f), (0, 0))
        exact = t.evaluate(2, f, f)
        self.assertEqual(exact["accuracy"], Q(27, 28))
        self.assertEqual(exact["negative_accuracy"], 0)
        self.assertEqual(exact["posterior_negative_if_all_negative"], Q(7, 34))
        self.assertEqual(exact["brier"], (Q(27 * 7, 34) + Q(189, 190)) / 224)

    def test_false_independence(self):
        iid = t.evaluate(2, Q(1, 8), Q(0))
        self.assertEqual(iid["accuracy"], Q(7, 8))
        self.assertEqual(iid["negative_accuracy"], Q(7, 8))
        self.assertEqual(iid["posterior_negative_if_all_negative"], Q(49, 76))

    def test_tie_is_positive(self):
        self.assertTrue(t.limit(Q(1, 29))["can_choose_negative"])
        self.assertFalse(t.limit(Q(1, 28))["can_choose_negative"])
        self.assertEqual(t.limit(Q(1, 28))["max_posterior_negative"], Q(1, 2))
