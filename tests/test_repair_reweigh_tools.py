"""R7270. Independent literal, disjointness and operation checks."""

import calendar
import json
import re
import unittest
from fractions import Fraction
from itertools import pairwise

import numpy as np
import rtm_repair_blindpair_tools as blind
import rtm_repair_farbank_tools as far
import rtm_repair_followon_inputs as follow
import rtm_repair_freshtrust_inputs as fresh
import rtm_repair_latepair_tools as late
import rtm_repair_querybank_tools as query
import rtm_repair_reliant_inputs as reliant
import rtm_repair_repeatlate_tools as repeat
import rtm_repair_reweigh_tools as tools
import rtm_repair_tagbank_tools as tag
import rtm_repair_valuelate_tools as value
from test_repair_followon_inputs import fields, key


class ReweighTools(unittest.TestCase):
    def test_bank_and_uniqueness(self):
        bank = tools.bank()
        self.assertEqual(bank.shape, (8, 20))
        self.assertEqual(bank.dtype.kind, "U")
        self.assertFalse(np.shares_memory(bank, tools.bank()))
        self.assertEqual(np.shape(tools.NAMES), (8, 2))
        self.assertEqual(len(set(np.ravel(tools.NAMES))), 16)
        seen = {}
        for literal in fields(bank, tools.execute):
            with self.subTest(text=literal):
                self.assertTrue(1 <= len(literal) <= 60)
                self.assertTrue(literal.isprintable())
                self.assertNotIn("`", literal)
                self.assertEqual(literal.strip(), literal)
                normalized = key(literal)
                self.assertIsNone(seen.get(normalized))
                seen[normalized] = literal
        self.assertEqual(len(seen), 480)

    def test_disjoint_from_ten_previous_banks(self):
        current = set(map(key, fields(tools.bank(), tools.execute)))
        for panel, execute in (
            (tag, tag.execute),
            (reliant, tag.execute),
            (far, far.execute),
            (fresh, far.execute),
            (follow, far.execute),
            (blind, blind.execute),
            (query, query.execute),
            (late, late.execute),
            (repeat, repeat.execute),
            (value, value.execute),
        ):
            with self.subTest(bank=panel.__name__):
                previous = set(map(key, fields(panel.bank(), execute)))
                self.assertEqual(current & previous, set())

    def test_analytical_properties(self):
        accents = str.maketrans("Éáãåçèéêíñóôöûü", "Eaaaceeeinooouu")
        field = r'("(?:[^"]|"")*"|[^",]+)'
        for g, row in enumerate(tools.bank()):
            for x in row:
                with self.subTest(group=g, literal=x):
                    a, b = (tools.execute(g, s, x) for s in (0, 1))
                    self.assertEqual(len({key(x), key(a), key(b)}), 3)
                    if g == 0:
                        record = re.fullmatch(",".join([field] * 3), x)
                        self.assertIsNotNone(record)
                        for i, y in ((1, a), (3, b)):
                            word = record[i]
                            if word.startswith('"'):
                                word = word[1:-1].replace('""', '"')
                            self.assertEqual(word, y)
                    elif g == 1:
                        sequence = list(map(int, x.split()))
                        totals = list(map(int, a.split()))
                        changes = list(map(int, b.split()))
                        self.assertEqual(
                            [j - i for i, j in pairwise([0, *totals])], sequence
                        )
                        self.assertEqual(
                            [sum(changes[:i]) for i in range(1, len(changes) + 1)],
                            sequence,
                        )
                    elif g == 2:
                        year, month = map(int, x.split("-"))
                        month_days = calendar.Calendar().itermonthdates(year, month)
                        active = [
                            d
                            for d in month_days
                            if d.month == month and d.isoweekday() <= 5
                        ]
                        self.assertEqual(active[0].isoformat(), a)
                        self.assertEqual(active[-1].isoformat(), b)
                    elif g == 3:
                        for output, base, prefix in ((a, 8, "0o"), (b, 16, "0x")):
                            self.assertTrue(output.startswith(prefix))
                            self.assertEqual(int(output[2:], base), int(x))
                    elif g == 4:
                        grid = json.loads(x)
                        h, w = len(grid), len(grid[0])
                        rows, cols = map(str.split, (a, b))
                        self.assertEqual(len(rows), h * w)
                        self.assertEqual(len(cols), h * w)
                        for j in range(h * w):
                            self.assertEqual(int(rows[j]), grid[j // w][j % w])
                            self.assertEqual(int(cols[j]), grid[j % h][j // h])
                    elif g == 5:
                        self.assertEqual(x.translate(accents), a)
                        self.assertTrue(a.isascii())
                        self.assertEqual("".join(c for c in x if ord(c) < 128), b)
                    elif g == 6:
                        for y, d in ((a, 10**9), (b, 2**30)):
                            self.assertRegex(y, r"^\d+\.\d{4}$")
                            self.assertEqual(
                                Fraction(y) * 10000, round(Fraction(int(x) * 10000, d))
                            )
                    else:
                        left, right = a.split(), b.split()
                        self.assertCountEqual(x.split(), left)
                        self.assertCountEqual(x.split(), right)
                        self.assertTrue(all(i < j for i, j in pairwise(left)))
                        suffixes = [
                            int("".join(c for c in item if c.isdigit()))
                            for item in right
                        ]
                        self.assertTrue(all(i < j for i, j in pairwise(suffixes)))

    def test_unseen_examples(self):
        for g, (x, a, b) in enumerate(
            (
                ('"Bay, 5",item,"Zone ""Y"""', "Bay, 5", 'Zone "Y"'),
                ("8 12 -2 9", "8 20 18 27", "8 4 -14 11"),
                ("2024-06", "2024-06-03", "2024-06-28"),
                ("255", "0o377", "0xff"),
                ("[[2,3,4],[6,7,8]]", "2 3 4 6 7 8", "2 6 3 7 4 8"),
                ("résumé", "resume", "rsum"),
                ("1073741824", "1.0737", "1.0000"),
                (
                    "a8.ppm a1.ppm a10.ppm",
                    "a1.ppm a10.ppm a8.ppm",
                    "a1.ppm a8.ppm a10.ppm",
                ),
            )
        ):
            with self.subTest(group=g):
                self.assertEqual(tools.execute(g, 0, x), a)
                self.assertEqual(tools.execute(g, 1, x), b)

    def test_invalid_input(self):
        for g, s, x in (
            (-1, 0, "x"),
            (8, 0, "a"),
            (0, 2, "a,b"),
            (0, 1, "a" + chr(96) + ",b"),
            (0, 1, "word"),
            (0, 0, 'a,"open'),
            (1, 1, "88 a"),
            (2, 0, "2017-03-09"),
            (2, 1, "2020-13"),
            (3, 0, "NaN"),
            (4, 0, "[[],[0]]"),
            (4, 1, "[[1,2],[3]]"),
            (4, 0, "[[false]]"),
            (5, 1, "漢字"),
            (6, 0, "-1"),
            (7, 1, "report.txt"),
        ):
            with self.subTest(group=g, x=x), self.assertRaises(ValueError):
                tools.execute(g, s, x)
