"""Hand fixtures for the CAPRAIL Bayesian decisions."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_caprail as c


class Caprail(unittest.TestCase):
    def test_marginals(self):
        for law in (*c.LAWS, c.PRODUCT):
            self.assertEqual(sum(law), 1)
            self.assertEqual(law[1] + law[3], F(1, 3))
            self.assertEqual(law[2] + law[3], F(1, 3))

    def test_ordered_evidence(self):
        self.assertEqual(c.likelihood(F(1, 4), (0, 1)), F(3, 16))
        self.assertEqual(c.transfer(()), F(1, 2))
        self.assertEqual(c.transfer((1,)), F(5, 8))
        self.assertEqual(c.transfer((0,)), F(3, 8))
        self.assertEqual(c.transfer((0, 1)), F(1, 2))
        self.assertEqual(c.transfer((1, 1)), F(7, 10))

    def test_ties(self):
        d = c.decide("selective", 1, 0, ())
        self.assertTrue(d.before)
        self.assertTrue(d.probe)
        self.assertEqual(d.after, (False, True, True, False))
        self.assertTrue(c.value(F(1, 3), 0)[2][0])
        d = c.decide("selective", 1, 0, (0, 0), cost=F(1, 30))
        self.assertFalse(d.probe)
        self.assertEqual(d.after, (True,) * 4)

    def test_asymmetric_gain(self):
        self.assertEqual(c.value(F(3, 10), 0)[1], F(1, 30))
        self.assertEqual(c.value(F(7, 10), 0)[1], F(1, 15))
        self.assertEqual(c.value(F(1, 2), 0)[1], F(1, 9))
        self.assertEqual(c.value(F(1, 4), 3)[1], 0)
        self.assertFalse(c.decide("selective", 0, 0, (1, 1)).probe)
        self.assertTrue(c.decide("selective", 1, 0, (1, 1)).probe)

    def test_information_boundary(self):
        with self.assertRaises(ValueError):
            c.decide("selective", 0, 0, (), F(1, 4))
        with self.assertRaises(ValueError):
            c.decide("oracle", 0, 0, ())
        self.assertFalse(c.decide("oracle", 0, 0, (), F(1, 4)).before)
        self.assertTrue(c.decide("trust", 0, 0, ()).before)
        self.assertFalse(c.decide("trust", 1, 0, ()).before)
        self.assertTrue(c.decide("independent", 1, 0, ()).before)
