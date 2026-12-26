import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_paca as p


class Game(unittest.TestCase):
    def test_twobytwo(self):
        value, prior, mix = p.restricted([(2, 1), (1, 3)])
        self.assertEqual(value, Q(5, 3))
        self.assertEqual(prior, [Q(2, 3), Q(1, 3)])
        self.assertEqual(mix, prior)

    def test_saddle(self):
        v, a, b = p.restricted([(1, 1, 1), (1, 1, 1), (2, 3, 4)])
        self.assertEqual((v, a, b), (2, [1, 0, 0], [0, 0, 1]))
        with self.assertRaises(ValueError):
            p.restricted([(0, 1)])

    def test_shared(self):
        self.assertEqual(len(p.PARTS), 15)
        self.assertEqual(p.mass((-1, 1), "0012"), 0)
        self.assertEqual(p.mass((-1, -1), "0012"), Q(57, 128))
        self.assertEqual(p.mass((1,), "0123"), p.mass((1,), None))

    def test_tie(self):
        prior = [Q(1, p.N)] * p.N
        self.assertEqual(p.oracle(prior, 0, 0), ((Q(3, 4),) * p.N, 0))
