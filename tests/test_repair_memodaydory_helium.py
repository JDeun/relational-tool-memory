import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_helium as h


class Helium(unittest.TestCase):
    def test_support(self):
        rows = h.histories()
        self.assertEqual(tuple(sorted(set(rows))), rows)
        self.assertEqual(len(rows), 24)
        self.assertEqual(sum(d for d, *_ in rows), 8)

    def test_conflict(self):
        self.assertEqual(h.pair(Q(3, 4), Q(-1, 2)), (Q(5, 8), Q(1, 4)))

    def test_neutral_second_pair(self):
        obs = h.posterior((0, 1, 1, 1, -1), Q(1, 2), Q(1, 4))
        self.assertEqual(obs, (Q(33, 1024), Q(10, 11), 0, Q(1, 2)))
        self.assertEqual(h.optimal(obs[2]), 1)

    def test_correlated_copy(self):
        obs = h.posterior((1, 1, 1, 1, 1), Q(3, 4), Q(1, 4))
        self.assertEqual(obs, (Q(27, 256), Q(17, 18), Q(7, 9), Q(8, 9)))

    def test_reverse(self):
        obs = h.posterior(h.reverse((1, 1, 1, 1, 1)), Q(3, 4), Q(1, 4))
        self.assertEqual(obs, (Q(27, 256), Q(-17, 18), Q(-7, 9), Q(8, 9)))

    def test_inconsistent(self):
        with self.assertRaises(ValueError):
            h.posterior((1, 1, 1, 1, -1), Q(3, 4), Q(1, 4))
