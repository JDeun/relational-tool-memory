"""Closed-form examples for the independent write-mask count."""

import unittest

from rtm_repair_memodaydory_quota_check import check


def blank():
    return [[0] * 6 for _ in range(16)]


class QuotaCheck(unittest.TestCase):
    def setUp(self):
        self.mask = [True] * 12 + [False] * 4

    def test_unconditional_floor(self):
        groups = check(blank(), blank(), self.mask, 64)
        self.assertEqual(set(groups), {"all", "quota", "exchange"})
        for key, n in (("all", 65536), ("quota", 784), ("exchange", 24)):
            self.assertEqual(
                groups[key],
                {
                    "count": n,
                    "maxHits": 0,
                    "maxLead": -64,
                    "wins": 0,
                    "ties": 0,
                    "atLeastObserved": n,
                    "leadAtLeastObserved": n,
                    "minLead": -64,
                    "minHits": 0,
                    "sumHits": 0,
                    "sumLead": -64 * n,
                },
            )

    def test_two_informative_blocks(self):
        off, on = blank(), blank()
        off[0] = [1, 2, 1, 1, 0, 0]
        on[0] = [4, 2, 1, 1, 0, 0]
        off[13] = [1, 0, 0, 0, 3, 0]
        on[13] = [2, 4, 0, 0, 1, 0]
        groups = check(off, on, self.mask, 2)
        # Blocks (0,13) in states 00,01,10,11 give (hits,lead) of
        # (2,-1), (3,-3), (5,2), (6,0). Observed is 10.
        # Fixing a block leaves C(7,6)=7 or C(7,5)=21 quota choices.
        # One swap may turn off 0 in two ways or turn on 13 in six ways.
        for key, (a, b, c, d) in (
            ("all", (16384,) * 4),
            ("quota", (49, 147, 147, 441)),
            ("exchange", (2, 0, 16, 6)),
        ):
            self.assertEqual(
                groups[key],
                {
                    "count": a + b + c + d,
                    "maxHits": 6,
                    "maxLead": 2,
                    "wins": c,
                    "ties": d,
                    "atLeastObserved": c + d,
                    "leadAtLeastObserved": c,
                    "minLead": -3 if b else -1,
                    "minHits": 2,
                    "sumHits": 2 * a + 3 * b + 5 * c + 6 * d,
                    "sumLead": -a - 3 * b + 2 * c,
                },
            )

    def test_invalid_blocks(self):
        for bad in (None, (), tuple(blank()), blank()[:-1], blank() + [[0] * 6]):
            with self.assertRaises(ValueError):
                check(bad, blank(), self.mask, 0)
        for row in ([0] * 5, [0] * 7, (0,) * 6, None):
            on = blank()
            on[3] = row
            with self.assertRaises(ValueError):
                check(blank(), on, self.mask, 0)
        for value in (True, False, 0.0, -1, 5, None):
            off = blank()
            off[15][5] = value
            with self.assertRaises(ValueError):
                check(off, blank(), self.mask, 0)

    def test_invalid_reference(self):
        for mask in (
            self.mask[:-1],
            self.mask + [False],
            tuple(self.mask),
            [1] + self.mask[1:],
            [True] * 11 + [False, True, False, False, False],
            [True] * 13 + [False] * 3,
            None,
        ):
            with self.assertRaises(ValueError):
                check(blank(), blank(), mask, 0)
        for value in (True, False, -1, 65, 3.0, None):
            with self.assertRaises(ValueError):
                check(blank(), blank(), self.mask, value)
