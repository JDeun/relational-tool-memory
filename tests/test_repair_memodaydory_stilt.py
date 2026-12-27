import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_stilt as s

X = (1, 0)
Y = (0, 1)


class Hand(unittest.TestCase):
    def test_duplicate_conflict(self):
        rows = [s.Row(0, X, (1, -1)), s.Row(1, X, (1, 1))]
        raw = s.full(rows, Q(1))
        reduced = s.compressed(s.group(rows), Q(1))
        self.assertEqual(raw, ((X, (Q(1, 3), -1)), (X, (Q(1, 3), 1))))
        self.assertEqual(reduced, ((X, (Q(2, 3), 0)),))
        self.assertEqual(s.summed(raw), dict(reduced))
        self.assertEqual(s.predict(reduced, Y, s.distance_kernel), (Q(1, 6), 0))
        naive = s.compressed(s.group(rows), Q(1), inverse=False)
        self.assertEqual(s.predict(naive, Y, s.distance_kernel), (Q(1, 8), 0))

    def test_tool_removed_before_averaging(self):
        kept = [s.Row(0, X, (1,))]
        held = [s.Row(1, X, (-1,)), s.Row(1, Y, (1,))]
        correct = s.compressed(s.group(kept), Q(1))
        leaked = s.compressed(s.group(kept), Q(1), source=s.group(kept + held))
        self.assertEqual(s.full(kept, Q(1)), correct)
        self.assertEqual(correct, ((X, (Q(1, 2),)),))
        self.assertEqual(leaked, ((X, (0,)),))
        self.assertEqual(s.predict(correct, Y), (Q(1, 8),))
        self.assertEqual(s.predict(leaked, Y), (0,))

    def test_two_distinct_points(self):
        rows = [s.Row(0, X, (1, 1)), s.Row(1, Y, (1, -1))]
        expected = ((X, (Q(4, 9), Q(4, 7))), (Y, (Q(4, 9), Q(-4, 7))))
        self.assertEqual(s.full(rows, Q(1)), expected)
        self.assertEqual(s.compressed(s.group(rows), Q(1)), expected)
        self.assertEqual(s.predict(expected, X), (Q(5, 9), Q(3, 7)))
        self.assertEqual(s.predict(expected, Y), (Q(5, 9), -Q(3, 7)))

    def test_uneven_multiplicity_and_repeated_input(self):
        z = (Q(3, 5), Q(4, 5))
        self.assertEqual(s.kernel(z, X), Q(16, 25))
        self.assertEqual(s.distance_kernel(z, Y), Q(81, 100))
        rows = [
            s.Row(1, z, (1,)),
            s.Row(0, X, (-1,)),
            s.Row(2, z, (-1,)),
            s.Row(2, z, (1,)),
        ]
        raw = s.full(rows)
        compact = s.compressed(s.group(rows))
        self.assertEqual(s.summed(raw), dict(compact))
        self.assertEqual(s.predict(raw, Y), s.predict(compact, Y, s.distance_kernel))
        self.assertNotEqual(
            s.predict(raw, Y), s.predict(s.compressed(s.group(rows), inverse=False), Y)
        )

    def test_unit_only(self):
        self.assertEqual(s.kernel(X, (-1, 0)), 0)
        with self.assertRaises(ValueError):
            s.group([s.Row(0, (1, 1), (-1,))])
