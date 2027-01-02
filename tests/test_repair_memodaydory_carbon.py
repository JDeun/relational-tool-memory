import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_carbon as c


class TestCarbon(unittest.TestCase):
    def test_rates(self):
        self.assertEqual(c.disagreement(0), Q(7, 32))
        self.assertEqual(c.disagreement(1), Q(25, 32))
        self.assertEqual(c.disagreement(Q(1, 4)), Q(23, 64))

    def test_enumerated_pair(self):
        self.assertEqual(c.enumerate_pair(Q(1, 2)), Q(1, 2))

    def test_binomial(self):
        self.assertEqual(c.mass(2, 1, Q(1, 2)), Q(1, 2))
        self.assertEqual(c.mass(0, 0, 1), Q(1))

    def test_empty(self):
        self.assertEqual(c.posterior(0, 0), Q(1, 2))
        self.assertEqual(set(c.errors(0, Q(1, 4)).values()), {Q(1, 16)})

    def test_one_pair(self):
        # Prior mean 1/2 and variance 1/8. One disagreement adds (9/16)*(1/8)/(1/2).
        self.assertEqual(c.posterior(1, 1), Q(41, 64))
        self.assertEqual(c.posterior(1, 0), Q(23, 64))

    def test_dedup(self):
        # At delta=1/2 the first sign is fair. Repeating it adds no information.
        self.assertEqual(c.errors(2, Q(1, 2))["once"], Q(9, 64) ** 2)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            c.mass(1, 2, Q(0))
        with self.assertRaises(ValueError):
            c.disagreement(Q(-1))
