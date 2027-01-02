"""GOOSENECK hand checks without registered designs or test histories."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_gooseneck as g


class Gooseneck(unittest.TestCase):
    def test_single_pair(self):
        masses, den = g.weights(2, F(1, 2))
        # With q=1/2 the two indicators are independent, each at rate 28/81.
        self.assertEqual(
            tuple(F(x, den) for x in masses),
            tuple(F(x, 81**2) for x in (53**2, 2 * 28 * 53, 28**2)),
        )

    def test_mode(self):
        self.assertEqual(g.posterior_indices((1, 1, 1)), (12, 24, 1))
        self.assertEqual(g.posterior_indices((2, 1, 2)), (20, 40, 0))
        self.assertEqual(g.posterior_indices((1, 1, 2)), (19, 32, 2))

    def test_exact_partition(self):
        cuts = (F(1, 8), F(1, 2), F(7, 8))
        self.assertEqual(g.representative(4, 8, cuts), F(1, 2))
        self.assertEqual(g.representative(3, 8, cuts), F(5, 16))
        self.assertEqual(g.representative(5, 8, cuts), F(11, 16))

    def test_boundary_decisions(self):
        self.assertEqual(g.decision(F(281, 2000)), (False, (1, 1, 1, 1)))
        self.assertEqual(g.decision(F(2, 11)), (True, (1, 1, 1, 0)))
        self.assertEqual(g.decision(F(1, 3)), (True, (0, 1, 1, 0)))

    def test_independent_probe(self):
        ask = (True, (0, 1, 1, 0))
        stop = (False, (1, 1, 1, 1))
        hit, xor, probes, net, diff, calls = g.conditional(F(0), ask, stop)
        self.assertEqual((hit, xor, probes), (F(3, 4) - F(5, 324), F(5, 9), F(1, 4)))
        self.assertEqual(net, hit - F(1, 800))
        self.assertEqual((diff, calls), (F(5, 36), F(1, 4)))
