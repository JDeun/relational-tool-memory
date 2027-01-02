import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_radon as r


class Radon(unittest.TestCase):
    def test_channel(self):
        self.assertEqual(r.channel(-2, -1, 1), (F(5, 64), -F(4, 5), -F(3, 4), F(3, 4)))
        self.assertEqual(sum(r.channel(*k)[0] for k in r.TARGETS), 1)

    def test_ambiguity(self):
        for k in range(5):
            a, b, c = r.moment(r.belief(k, 0, 0, 0, 0))
            self.assertEqual(a, F(1, 2))
            self.assertEqual(b, a * c)

    def test_symmetric(self):
        w = (F(1, 4),) * 4
        z, v = r.summaries(w, 0, 1, -1)
        self.assertEqual(v, (0, 0, 0, -F(3, 4)))
        self.assertEqual(z, F(3, 32))
        self.assertEqual(r.expand(w, 0, 1, -1)[0], z * F(7, 32))

    def test_boundaries(self):
        with self.assertRaises(ValueError):
            r.moment((0,) * 4)
        with self.assertRaises(ValueError):
            r.channel(1, 1, 1)
        with self.assertRaises(ValueError):
            r.likelihood(1, 2, 0)

    def test_swap(self):
        self.assertEqual(r.sensor("P", 1, -1), F(1, 2))
        self.assertEqual(r.sensor("N", 1, -1), -F(1, 2))
        self.assertEqual(r.sensor("C", 1, -1), -F(2, 3))
