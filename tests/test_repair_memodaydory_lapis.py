"""Small exact timing and fee examples for LAPIS."""

import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_lapis as l


class LapisTest(unittest.TestCase):
    def test_channel(self):
        p = l.channel(Q(1, 4), Q(1, 2))
        self.assertEqual(p["1"], (Q(1, 8), Q(3, 8)))
        self.assertEqual(p["missing"], (Q(1, 2),) * 2)

    def test_missing_fee(self):
        score = l.Score(0, 1, 0, 0, 1)
        self.assertEqual(score.net(Q(1, 8), 2), 1 - Q(1, 2048))

    def test_ties(self):
        skip = l.Score(0, 0, 0, 0, 0)
        repeat = l.Score(0, Q(1, 128), 1, 0, 0)
        choices = {0: (skip, skip), 7: (repeat, repeat), 8: (repeat, repeat)}
        self.assertEqual(l.best(choices, 0, 1), 0)
        self.assertEqual(l.best(choices, 0, 2), 7)

    def test_order(self):
        zero = l.Score(0, 0, 0, 0, 0)
        win = l.Score(0, 1, 1, 0, 0)
        lose = l.Score(0, 0, 1, 0, 0)
        branches = {
            "0": {0: (zero, zero), 7: (win, zero), 8: (lose, zero)},
            "1": {0: (zero, zero), 7: (zero, lose), 8: (zero, win)},
        }
        self.assertEqual(l.choose(branches, "before", 0, 1)[0], {"0": 7, "1": 8})
        self.assertEqual(l.choose(branches, "after", 0, 1)[0], {"fixed": 7})

    def test_pooled_decision(self):
        # U when the original device is likely, D when the fresh device is likely.
        class Binary:
            mass = 1

            def raw(self, q):
                return (
                    (128, 0, 0, 128, 0, 0, 0, 0)
                    if q >= Q(1, 2)
                    else (0, 0, 0, 0, 128, 0, 0, 128)
                )

        tables = (
            [(1, 1), (0, 1), (1, 0), (0, 1), (1, 0)],
            [(1, 1), (1, 0), (0, 1), (1, 0), (0, 1)],
        )
        scored = l.options(Binary(), tables, 0, (1, 1), "after")
        self.assertEqual([v.hits for v in scored[8]], [1, 1])
        self.assertEqual([v.marker for v in scored[0]], [0, 0])
        self.assertEqual([v.marker for v in scored[8]], [2, 2])
