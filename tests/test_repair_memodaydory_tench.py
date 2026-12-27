import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_tench as t


class PaidRecords(unittest.TestCase):
    def test_missing_advances_clock(self):
        x = ((Q(1, 3), Q(1), Q(-1)),)
        p, acc, state = t.step(x, 0)
        self.assertEqual((p, acc, state[0][2]), (1, 1, -Q(1, 3)))

    def test_mass(self):
        x = ((Q(1, 2), Q(1), Q(1)),)
        self.assertEqual(t.step(x, -1)[0], Q(1, 10))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            t.step(t.START, 2)
        with self.assertRaises(ValueError):
            t.repair((0, 1, -1), 0)

    def test_fair_last_step(self):
        x = ((Q(1, 3), Q(1), Q()),)
        self.assertEqual(t.value(x, 1, False), Q(1, 2))
        self.assertEqual(t.value(x, 1, True), Q(9, 10) - t.COST)

    def test_paths_single_known(self):
        x = {(0, -1, 1): Q(1, 7)}
        self.assertEqual(t.by_paths(x, False), 2)
        self.assertEqual(t.by_paths(x, True), 2 - t.COST)

    def test_time_mask(self):
        self.assertEqual(t.name((1, 0, -1)), "+.-")
