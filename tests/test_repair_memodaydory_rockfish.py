import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_rockfish as f


class Transfer(unittest.TestCase):
    def test_zero_reliability(self):
        _, triple = f.observable(Q(), Q())
        self.assertEqual(f.identify(triple), (None, Q()))

    def test_negative_direction(self):
        ab, aa = f.moments(-Q(2, 5), -Q(2, 3))
        self.assertEqual(f.identify(f.observable(ab, aa)[1]), (-Q(2, 5), Q(2, 3)))

    def test_bounds(self):
        with self.assertRaises(ValueError):
            f.moments(Q(2), Q(1, 2))
        with self.assertRaises(ValueError):
            f.observable(Q(1), Q(-1))

    def test_missing(self):
        law = {(1, 1, -1, 1): Q(1, 4), (1, -1, 1, -1): Q(1, 4), (-1, 1, 1, 1): Q(1, 2)}
        success, report = f.by_paths(law, 1, "stop")
        self.assertEqual(success, Q(1, 2))
        self.assertEqual(report["none"]["decision"], 0)

    def test_zero_probability(self):
        hits, cases = f.by_moments(Q(0), Q(1, 2), True, -1, "repeat_A")
        self.assertEqual(hits, Q(1, 2))
        self.assertEqual(set(cases), {"-1"})

    def test_perfects(self):
        law = f.hidden(Q(-1), Q(1))
        self.assertEqual(law[1, -1, 1, -1], Q(1, 2))
        self.assertEqual(law[-1, 1, -1, 1], Q(1, 2))
