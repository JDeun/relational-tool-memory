"""Toy out-of-design histories and posterior checks."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_knot_grade as g
import rtm_repair_memodaydory_knot_policy as p


class KnotPolicy(unittest.TestCase):
    def test_support(self):
        self.assertEqual(p.fit(), (F(1, 3),) * 3)
        self.assertEqual(p.fit((1, 2, 1)), (0, 1, 0))
        self.assertEqual(p.fit((16, 8, 1)), (1, 0, 0))
        with self.assertRaises(ValueError):
            p.fit((0, 0, 1))
        with self.assertRaises(ValueError):
            p.fit((0, 0, 0))

    def test_shrinkage(self):
        self.assertEqual(p.predict_rate(1, 1, p.fit()), F(31, 50))
        self.assertEqual(p.predict_rate(1, 0, p.fit()), F(19, 50))
        self.assertEqual(p.predict_rate(6, 3, p.fit()), F(1, 2))
        self.assertLess(p.predict_rate(5, 5, p.fit()), F(4, 5))

    def test_marker_posterior(self):
        for hit in (0, 1):
            for cue in (0, 1):
                rate = F(7, 12)
                means = F(3, 11), F(5, 11)
                f, belief = p.read(rate, hit, cue, means)
                q = p.gate(rate, hit, cue)
                self.assertAlmostEqual(f, q)
                self.assertAlmostEqual(belief, g.mix(q, means))

    def test_synthetic_audit(self):
        for row in ((1, 2, 1, 0, 1), (7, 3, 3, 2, 0), (6, 2, 5, 4, 1)):
            k = p.plan(row, p.fit(), "key")
            self.assertEqual(k, p.plan(row, p.fit(), "direct"))
            _, _, error = g.compare(row, p.fit(), k)
            self.assertLess(error, 1e-12)
            self.assertTrue(g.restore(row, p.fit())[0])
            with self.assertRaises(ValueError):
                p.plan(row, p.fit(), "cue", 1 - p.plan(row, p.fit(), "cue"))

    def test_pairs(self):
        for arm in p.ARMS:
            a, b = (1, 4, 3, 2, 0), (4, 1, 3, 2, 1)
            k = p.plan(a, p.fit(), arm)
            self.assertEqual(1 - k, p.plan(b, p.fit(), arm))
            first = p.plan(a, p.fit(), arm, k)
            second = p.plan(b, p.fit(), arm, 1 - k)
            self.assertAlmostEqual(first[0] + second[0], 1)
            self.assertAlmostEqual(first[1], second[1])
            self.assertAlmostEqual(first[2][1], second[2][1])

    def test_tie(self):
        for q in (0.5, F(1, 2)):
            self.assertEqual(p.choose(q, (F(2, 11), F(9, 11))), 0)
            self.assertEqual(p.bit(q), 0)
