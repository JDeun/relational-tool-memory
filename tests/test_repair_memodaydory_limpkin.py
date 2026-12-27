"""Small rational matrix hand checks independent of the cosine grid."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_limpkin as m


class TestLimpkin(unittest.TestCase):
    def test_polynomial(self):
        a = ((2, 1, 0), (1, 2, 0), (0, 0, 4))
        self.assertEqual(m.charpoly(a), (1, -8, 19, -12))
        self.assertTrue(m.eigenpair(a, (1, -1, 0), 1))

    def test_nullity(self):
        self.assertEqual(m.nullity(m.I), 0)
        self.assertEqual(m.nullity(m.add(m.I, m.I, -1)), 3)
        p = m.projector((1, 2, 0))
        self.assertEqual(m.nullity(p), 2)
        self.assertEqual(m.nullity(m.add(m.I, p, -1)), 1)
        self.assertEqual(p[0][1], Q(2, 5))

    def test_cross_term(self):
        u, v = m.I[:2]
        a = m.symmetric(u, v)
        self.assertEqual(m.mv(a, u), v)
        self.assertEqual(m.square(a), m.add(m.projector(u), m.projector(v)))
