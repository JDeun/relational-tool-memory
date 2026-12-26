import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_rhenium as r


class Rhenium(unittest.TestCase):
    def test_reference(self):
        self.assertEqual(r.raw((-1, 1, -1), 2)[1, 1], Q(1, 8))
        self.assertEqual(r.emission((-1, 1, -1), 2), (Q(3, 4), Q(1, 4)))

    def test_sources(self):
        w = (-1, 1, -1)
        self.assertEqual(r.emission(w, 0), (Q(1, 3), Q(2, 3)))
        self.assertEqual(r.emission(w, 1), (Q(2, 3), Q(1, 3)))

    def test_unknown_orientation(self):
        self.assertEqual(r.posterior((1,) * 4), (Q(25, 324), (0, 0, Q(9, 25), 0)))

    def test_consistent_history(self):
        self.assertEqual(
            r.posterior((1,) * 6),
            (Q(125, 5184), (Q(12, 25), Q(12, 25), Q(9, 25), Q(4, 5))),
        )

    def test_cancelled_votes(self):
        self.assertEqual(r.posterior((1, -1) * 3)[1], (0, 0, 0, 0))

    def test_reject(self):
        for bad in ((1,) * 3, (1, 1, 0, -1)):
            with self.assertRaises(ValueError):
                r.posterior(bad)
