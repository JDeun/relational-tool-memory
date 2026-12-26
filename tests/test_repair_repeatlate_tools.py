"""R7201. Independent literal, disjointness and operation checks."""

import unittest
from datetime import date, timedelta
from fractions import Fraction
from xml.dom import minidom

import numpy as np
import rtm_repair_blindpair_tools as blind
import rtm_repair_farbank_tools as far
import rtm_repair_followon_inputs as follow
import rtm_repair_freshtrust_inputs as fresh
import rtm_repair_latepair_tools as late
import rtm_repair_querybank_tools as query
import rtm_repair_reliant_inputs as reliant
import rtm_repair_repeatlate_tools as tools
import rtm_repair_tagbank_tools as tag
from test_repair_followon_inputs import fields, key


class RepeatLateTools(unittest.TestCase):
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

    def test_disjoint_from_eight_previous_banks(self):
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
        ):
            with self.subTest(bank=panel.__name__):
                previous = set(map(key, fields(panel.bank(), execute)))
                self.assertEqual(current & previous, set())

    def test_analytical_properties(self):
        for g, row in enumerate(tools.bank()):
            for x in row:
                with self.subTest(group=g, literal=x):
                    a, b = (tools.execute(g, s, x) for s in (0, 1))
                    self.assertEqual(len({key(x), key(a), key(b)}), 3)
                    if g == 0:
                        self.assertEqual(list(a), sorted(set(x), key=x.index))
                        self.assertEqual(list(b), sorted(set(x), key=x.rindex))
                    elif g == 1:
                        u, v = x.split()
                        self.assertEqual(sorted(a + a + b), sorted(u + v))
                        self.assertEqual(sorted(a), list(a))
                        self.assertEqual(sorted(b), list(b))
                        for c in set(u + v):
                            self.assertEqual(a.count(c), min(u.count(c), v.count(c)))
                    elif g == 2:
                        with minidom.parseString(str(x)) as doc:
                            root = doc.documentElement
                            self.assertEqual(a, root.getAttribute("label"))
                            self.assertEqual(b, root.firstChild.data)
                    elif g == 3:
                        u, v, p, q = map(int, x.replace("|", " ").split())
                        product = complex(u, -v) * complex(p, q)
                        self.assertEqual(complex(int(a), int(b)), product)
                    elif g == 4:
                        values = [Fraction(n) for n in x.split()]
                        average = sum(values) / len(values)
                        square = sum(v**2 for v in values) / len(values)
                        for actual, expected in ((a, square - average**2), (b, square)):
                            self.assertEqual(len(actual.split(".")[1]), 4)
                            self.assertEqual(Fraction(actual), round(expected, 4))
                    elif g == 5:
                        iso = date.fromisocalendar(*map(int, a.split("-")))
                        year, day = map(int, b.split("-"))
                        self.assertEqual(iso.isoformat(), x)
                        self.assertEqual(
                            date(year, 1, 1) + timedelta(days=day - 1), iso
                        )
                    elif g == 6:
                        alphabet = [
                            "abc",
                            "def",
                            "ghi",
                            "jkl",
                            "mno",
                            "pqrs",
                            "tuv",
                            "wxyz",
                        ]
                        self.assertEqual(len(a.split()), len(x))
                        for letter, digit in zip(x, a.split(), strict=True):
                            self.assertIn(letter, alphabet[int(digit) - 2])
                        self.assertEqual(
                            "".join(chr(int(n) + 96) for n in b.split()), x
                        )
                    else:
                        values = list(map(int, x.split()))
                        extremes = list(
                            zip(map(int, a.split()), map(int, b.split()), strict=True)
                        )
                        self.assertEqual(len(extremes), len(values) - 1)
                        for i, pair in enumerate(extremes):
                            self.assertEqual(list(pair), sorted(values[i : i + 2]))

    def test_unseen_examples(self):
        for g, (x, a, b) in enumerate(
            (
                ("bananas", "bans", "bnas"),
                ("aabbbcc abbbbd", "abbb", "abccd"),
                ('<pet label="cats &amp; dogs">fish</pet>', "cats & dogs", "fish"),
                ("2 3 | -5 4", "2", "23"),
                ("1 2 3 4", "1.2500", "7.5000"),
                ("2019-12-30", "2020-01-1", "2019-364"),
                ("PwEz", "7 9 3 9", "16 23 5 26"),
                ("7 2 -3 -3 5", "2 -3 -3 -3", "7 2 -3 5"),
            )
        ):
            with self.subTest(group=g):
                self.assertEqual(tools.execute(g, 0, x), a)
                self.assertEqual(tools.execute(g, 1, x), b)

    def test_invalid_input(self):
        for g, s, x in (
            (-1, 0, "abc"),
            (8, 1, "abc"),
            (0, 2, "abc"),
            (0, 0, "ab`c"),
            (0, 1, ""),
            (1, 1, "single"),
            (2, 0, "<item>missing</item>"),
            (2, 1, "<bad"),
            (3, 1, "2 3 | 1"),
            (4, 0, "11 NaN"),
            (5, 1, "2003-02-29"),
            (6, 0, "z1"),
            (7, 0, "6"),
        ):
            with self.subTest(value=x), self.assertRaises(ValueError):
                tools.execute(g, s, x)
