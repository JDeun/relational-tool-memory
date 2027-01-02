import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_hare as h


class Probe(unittest.TestCase):
    def test_copy(self):
        for s in (False, True):
            self.assertEqual(h.joint(1, -1, 0, s), 0)
            self.assertEqual(h.joint(-1, -1, 0, s), Q(13, 32))

    def test_bounds(self):
        with self.assertRaises(ValueError):
            h.least(-1)
        self.assertEqual(h.upper(0, 0), h.FALL)
        self.assertEqual(h.score(0, 1, 0), h.FALL)

    def test_tie(self):
        a, b = h.thresholds()
        self.assertEqual(h.score(1, a, 1), h.score(0, a, 1))
        self.assertEqual(h.score(1, b, 1), h.score(2, b, 1))
