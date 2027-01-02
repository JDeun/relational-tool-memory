"""Literal integrity and independent examples for the R7168 tools."""

import unittest
from datetime import date

import numpy as np
import rtm_repair_blindpair_tools as blind
import rtm_repair_farbank_tools as far
import rtm_repair_followon_inputs as follow
import rtm_repair_freshtrust_inputs as fresh
import rtm_repair_querybank_tools as tools
import rtm_repair_reliant_inputs as reliant
import rtm_repair_tagbank_tools as tag
from test_repair_followon_inputs import fields, key


class QueryBank(unittest.TestCase):
    def test_literal_bank(self):
        values = tools.bank()
        self.assertEqual(values.shape, (8, 20))
        self.assertEqual(values.dtype.kind, "U")
        self.assertFalse(np.shares_memory(values, tools.bank()))
        self.assertEqual(np.shape(tools.NAMES), (8, 2))
        self.assertEqual(len(set(np.ravel(tools.NAMES))), 16)
        unique = set()
        for x in fields(values, tools.execute):
            with self.subTest(text=x):
                self.assertTrue(1 <= len(x) <= 60)
                self.assertTrue(x.isprintable())
                self.assertEqual(x, x.strip())
                self.assertNotIn("`", x)
                self.assertNotIn(key(x), unique)
                unique.add(key(x))
        self.assertEqual(len(unique), 480)

    def test_disjoint_from_previous_panels(self):
        current = set(map(key, fields(tools.bank(), tools.execute)))
        for panel, execute in (
            (tag, tag.execute),
            (reliant, tag.execute),
            (far, far.execute),
            (fresh, far.execute),
            (follow, far.execute),
            (blind, blind.execute),
        ):
            with self.subTest(panel=panel.__name__):
                previous = set(map(key, fields(panel.bank(), execute)))
                self.assertEqual(current & previous, set())

    def test_paired_invariants(self):
        for g, row in enumerate(tools.bank()):
            for x in row:
                with self.subTest(group=g, literal=x):
                    a, b = (tools.execute(g, side, x) for side in (0, 1))
                    self.assertEqual(len({key(x), key(a), key(b)}), 3)
                    if g in (0, 1, 6):
                        self.assertEqual(sorted(a), sorted(b))
                    if g in (0, 6):
                        for side, y in enumerate((a, b)):
                            self.assertEqual(tools.execute(g, side, y), x)
                    if g == 2:
                        left, day, right = map(date.fromisoformat, (a, x, b))
                        self.assertEqual(left.weekday(), 4)
                        self.assertEqual(right.weekday(), 4)
                        self.assertTrue(1 <= (day - left).days <= 7)
                        self.assertTrue(1 <= (right - day).days <= 7)
                    if g == 5:
                        seq = list(map(int, x.split()))
                        self.assertEqual(int(a) + int(b), sum(seq) * (len(seq) + 1))

    def test_unseen_examples(self):
        for g, (x, a, b) in enumerate(
            (
                ("abcde", "badce", "acbed"),
                ('{"t":2,"m":-3,"s":10}', "m t s", "s t m"),
                ("2024-03-01", "2024-02-23", "2024-03-08"),
                ("via=W%2B1&via=middle&via=Z+2", "W+1", "Z 2"),
                ("-3,2;4,6", "11", "7"),
                ("1 3 -2 4", "17", "13"),
                ("lemon", "lomen", "nemol"),
                ("blue (민트) gold (비단)", "민트 비단", "blue gold"),
            )
        ):
            with self.subTest(group=g):
                self.assertEqual(tools.execute(g, 0, x), a)
                self.assertEqual(tools.execute(g, 1, x), b)

    def test_bad_literals(self):
        for g, side, x in (
            (8, 0, "abc"),
            (1, 3, "obj"),
            (0, 1, "even"),
            (0, 1, "a`b"),
            (1, 0, '{"red":1,"green":1}'),
            (1, 1, "[1,2]"),
            (2, 0, "2021-02-29"),
            (3, 1, "via=solo"),
            (3, 0, "via=&via=b"),
            (4, 0, "3,4;2"),
            (5, 1, "100"),
            (6, 0, "abc3"),
            (7, 1, "x (y"),
        ):
            with self.subTest(group=g, input=x), self.assertRaises(ValueError):
                tools.execute(g, side, x)
