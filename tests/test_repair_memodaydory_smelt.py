import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_smelt as s


class Moments(unittest.TestCase):
    def test_known_sign(self):
        x = s.Memory(Q(1), Q(1, 2), Q(1, 2))
        p, y = s.observe(x, -1)
        self.assertEqual(p, Q(1, 10))
        self.assertEqual(y, s.Memory(Q(1, 2), Q(1, 4), Q(1, 2)))

    def test_uninformative_group(self):
        x = s.Memory(Q(0), Q(0), Q(0))
        self.assertEqual(s.trace((-1, 1), x), (Q(1, 4), x))
        self.assertEqual(s.compact(x), (Q(101, 100), Q(102, 100)))

    def test_no_false_evidence(self):
        with self.assertRaises(ValueError):
            s.observe(s.INITIAL, 0)
        with self.assertRaises(ValueError):
            s.latent((1, -1))

    def test_tie(self):
        self.assertEqual(s.decide((Q(1), Q(1))), "skip")

    def test_known_path(self):
        law = {(Q(1, 2), 1, -1): Q(1)}
        self.assertEqual(s.full_value(law, False), 2)
        self.assertEqual(s.full_value(law, True), 2 - s.COST)

    def test_symmetric(self):
        a = s.Memory(Q(1, 3), Q(1, 6), Q(1, 4))
        b = s.Memory(-a.m, -a.n, a.c)
        self.assertEqual(s.compact(a), s.compact(b))
