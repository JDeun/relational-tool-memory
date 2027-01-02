import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_guppy as g


class Revisions(unittest.TestCase):
    def test_cutoff(self):
        self.assertEqual(g.direction(Q(1, 4)), 0)
        self.assertEqual(g.direction(Q(1, 16)), -1)
        self.assertEqual(g.direction(Q(7, 8)), 1)

    def test_prior(self):
        self.assertEqual(g.predict(Q(1)), Q(7, 8))
        self.assertEqual(g.predict(Q(1, 2)), Q(1, 2))

    def test_measurement(self):
        self.assertEqual(g.read(Q(1, 2), -1, Q(5, 8)), (Q(1, 2), Q(3, 8)))
        with self.assertRaises(ValueError):
            g.read(Q(1, 2), 0, g.OLD)

    def test_known_sign(self):
        z = g.solve(Q(1), 1, Q(1, 10))
        self.assertEqual(z.value, g.Value(1, 0, 0))

    def test_half(self):
        z = g.solve(Q(1, 2), 1, Q(1, 10))
        self.assertEqual(z.value, g.Value(Q(15, 16), 0, 1))

    def test_independent(self):
        prior = (((1,), Q(2, 5)), ((-1,), Q(3, 5)))
        self.assertEqual(g.expand(prior, 1, Q(1, 2), "adaptive")[0], g.Value(0, 1, 0))

    def test_reverse(self):
        x = (-1, 1, 1)
        self.assertEqual(g.flip_first(g.flip_first(x)), x)
        self.assertEqual(g.multiply((1, 2, 0, 1), (1, 0, 3, 1)), (7, 2, 3, 1))
