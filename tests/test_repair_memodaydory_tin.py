import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_tin as t


class TestTin(unittest.TestCase):
    def test_path(self):
        self.assertEqual(len(tuple(t.paths())), 85)

    def test_copy(self):
        p = (("R", 0), ("F", 1), ("R", 1))
        self.assertEqual(t.count(p, 0, 1, Q(1, 8)), 0)
        self.assertEqual(t.count(p, 0, 0, Q(1, 8)), 49)

    def test_tie(self):
        self.assertEqual(t.Law().plan(1, 1, 2), (0, (0,) * 8))

    def test_positive(self):
        self.assertEqual(t.Law().plan(Q(1, 2), Q(1, 4), 1), (Q(1, 8), (1,) * 8))

    def test_replay(self):
        self.assertEqual(t.Law().replay((("R", 1, 1),) * 8), (Q(1, 2), Q(1, 2), 1, 0))

    def test_cost(self):
        with self.assertRaises(ValueError):
            t.Law().plan(1, 1, -1)

    def test_unrelated(self):
        law = t.Law(shift=Q(1, 2))
        self.assertTrue(all(a == b for case in law.cases for a, b in case.values()))

    def test_zero(self):
        law = t.Law(copy=0)
        x = law.replay((("F", 0, 1),) * 8)
        y = law.replay((("R", 0, 1),) * 8)
        self.assertEqual(x[:2], y[:2])
