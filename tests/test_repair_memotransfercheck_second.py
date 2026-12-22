"""Arithmetic checks for the second half of the R7966 transfer panel."""

import unittest
from collections import Counter

from rtm_repair_memotransfercheck_second import FIELDS, pairs


class TransferSecond(unittest.TestCase):
    def test_outputs_and_balance(self):
        rows = pairs()
        self.assertEqual(len(set(FIELDS)), 8)
        self.assertEqual(len(rows), len(FIELDS) * 4)
        self.assertEqual(len({row[0] for row in rows}), 32)
        seen = set()
        agreement = [Counter(), Counter()]
        for i, (name, descriptions, functions, h, p, q, reference) in enumerate(rows):
            with self.subTest(tool=name):
                self.assertEqual(len(set(descriptions)), 2)
                self.assertEqual(len(functions), 2)
                outputs = []
                directions = []
                for args in (h, p, q):
                    self.assertNotIn(args, seen)
                    seen.add(args)
                    self.assertIn(len(args), (4, 5))
                    self.assertTrue(all(type(k) is int and k > 0 for k in args))
                    a, b = (f(*args) for f in functions)
                    self.assertTrue(all(type(y) is int and y > 0 for y in (a, b)))
                    outputs.extend((a, b))
                    directions.append((a > b) - (a < b))
                self.assertEqual(tuple(outputs), reference)
                self.assertEqual(
                    [v == 0 for v in directions], [i % 4 == 0, i % 4 == 1, False]
                )
                for slot in range(2):
                    agreement[slot][directions[slot] * directions[2]] += 1
        for counts in agreement:
            self.assertEqual(counts, {-1: 12, 0: 8, 1: 12})

    def test_rounding_at_batch_and_cut_boundaries(self):
        tools = {row[0]: row[2] for row in pairs()}
        single, dual = tools["chocolate_stamp_sessions"]
        for count in range(10, 34):
            self.assertEqual(single(count, 3, 7, 4), len(range(0, count, 7)))
            self.assertEqual(dual(count, 3, 7, 4), len(range(0, count - 3, 8)))
        _, with_gap = tools["chocolate_loaf_bars"]
        for length in range(55, 100):
            # A gap is necessary between bars only, never at the end.
            self.assertEqual(with_gap(length, 2, 12, 3), len(range(12, length + 1, 15)))

    def test_progressions_and_partial_groups(self):
        tools = {row[0]: row[2] for row in pairs()}
        ramp, equal = tools["chime_tube_cm"]
        grouped, staggered = tools["balloon_parade_minutes"]
        for n in range(2, 17):
            self.assertEqual(ramp(n, 17, 3, 5), sum(17 + 3 * i for i in range(n)))
            self.assertEqual(equal(n, 17, 3, 5), sum(22 for _ in range(n)))
            self.assertEqual(
                grouped(n, 4, 11, 5, 7), 7 + sum(11 for _ in range(0, n, 4))
            )
            self.assertEqual(staggered(n, 4, 11, 5, 7), max(range(0, 5 * n, 5)) + 11)
