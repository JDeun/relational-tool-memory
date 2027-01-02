"""Short exact examples for ALGOL."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_algol as a


class AlgolTest(unittest.TestCase):
    def test_single(self):
        rows = a.laws(1)["A"]
        self.assertEqual(rows["now"], [(8, 104), (392, 296)])
        self.assertEqual(rows["next"], [(56, 56), (344, 344)])

    def test_earliest_bit_determines_next_b(self):
        # Both B rates make the third state identical to the first.
        now = a.laws(2)["B"]["now"]
        future = a.laws(2)["B"]["next"]
        self.assertEqual(Q(now[2][0], sum(now[2])), Q(4, 14))
        self.assertEqual(Q(future[2][0], sum(future[2])), Q(46, 86))

    def test_lag_two(self):
        # Only the first/last covariance remains after mixing the two rates.
        for law in a.laws(3).values():
            rows = law["now"]
            self.assertEqual(
                Q(sum(rows[7]), sum(map(sum, rows))), Q(43**3 + 43 * 9, 50**3)
            )

    def test_tv(self):
        self.assertEqual(
            a.distance([(1, 2), (1, 0)], [(1, 0), (2, 1)]), (Q(1, 2), Q(3, 4))
        )

    def test_pooled_evidence(self):
        u, d = a.combine([(3, 1)], [(1, 7)])[0]
        self.assertEqual(Q(u, u + d), Q(1, 3))

    def test_empty(self):
        with self.assertRaises(ValueError):
            a.laws(0)
