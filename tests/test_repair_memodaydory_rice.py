import unittest
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_rice as r


class TestRice(unittest.TestCase):
    def test_mass(self):
        z = (1, 1, 1)
        self.assertEqual(r.latent_mass(z, (1, 1, 1), z), Q(7, 8) ** 3)
        self.assertEqual(r.latent_mass(z, (0, 0, 0), z), Q(1, 8))
        self.assertEqual(r.coefficients(z, z, 1, -1, -1), (64, 24, 6, -15))
        with self.assertRaises(ValueError):
            r.vector((0, 1, 2))

    def test_prior(self):
        a = (1, -1, 1)
        self.assertEqual(sum(r.likelihood(v, 1, -1) for v in r.TRIPLES), 16**3)
        self.assertEqual(r.likelihood(a, 1, -1), 11 * 10 * 6)
        self.assertEqual(
            r.grade((0, 0, 0), ((0, (0,)),) * 64), (Q(1, 4), 0, 0, Q(1, 4))
        )

    def test_tie(self):
        self.assertEqual(r.decide([((32, 32),), ((16, 16), (16, 16))]), (0, (0,)))
        self.assertEqual(
            r.decide([((32, 32),), ((16, 16), (16, 16)), ((0, 32), (32, 0))]),
            (2, (1, 0)),
        )

    def test_channel(self):
        self.assertEqual(
            max(
                abs(r.mean_num(t, x, y, u, s))
                for t, (x, y, u, s) in product(r.TRIPLES, product(r.BITS, repeat=4))
            ),
            15,
        )
