import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_fir as f


class Fir(unittest.TestCase):
    def test_index(self):
        freq = f.count([(1, -1, 1, 1, -1, -1, -1, -1, -1, 1), (-1,) * 10])
        self.assertEqual(freq[5][65], 1)
        self.assertEqual(freq[0][0], 1)

    def test_smoothing(self):
        base = [[0] * 128 for _ in range(8)]
        for independent in (False, True):
            v = f.smooth(base, independent)
            self.assertTrue(all(w == v[0] for w in v))
            self.assertEqual(len(set(v[0])), 1)

    def test_stop(self):
        states = f.marginalize([[1] * 128 for _ in range(8)])
        dec, _, _, fixed, _, scores = f.plan(states, F(3, 4))
        self.assertEqual(fixed, ())
        self.assertEqual(len(dec), 264)
        self.assertEqual(set(dec.values()), {(0, 3)})
        self.assertEqual(scores["adaptive"].metrics()["net"], "1/4")

    def test_exploration(self):
        # A constructed control law where the first two checks reveal both signs.
        w = [
            [int(tuple(z[3:5]) == xy) for z in f.KEYS]
            for xy in list(f.product(f.SIGNS, repeat=2)) * 2
        ]
        states = f.marginalize(w)
        dec, _, _, fixed, _, scores = f.plan(states, F(1, 2))
        self.assertEqual(fixed, (0, 1))
        self.assertEqual(dec[f.ROOTS[0]][0], 1)
        self.assertEqual(scores["adaptive"].metrics()["net"], "31/32")

    def test_estimate(self):
        self.assertEqual(f.fraction((F(7, 8), F(1, 8)), 2, 8), F(5, 6))
        self.assertEqual(f.fraction((F(1, 8), F(7, 8)), 0, 8), 0)
        with self.assertRaises(ValueError):
            f.fraction((0, 1), 9, 8)

    def test_repeat(self):
        z = f.observe(f.ROOTS[0], 2, 1)
        with self.assertRaises(ValueError):
            f.observe(z, 2, -1)
