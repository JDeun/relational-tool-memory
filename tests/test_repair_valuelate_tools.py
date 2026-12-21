"""R7225. Independent literal, disjointness and operation checks."""

import json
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
import rtm_repair_tagbank_tools as tag
import rtm_repair_valuelate_tools as tools
from test_repair_followon_inputs import fields, key


class ValueLateTools(unittest.TestCase):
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

    def test_disjoint_from_nine_previous_banks(self):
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
                        for word, asc, desc in zip(
                            x.split(), a.split(), b.split(), strict=True
                        ):
                            self.assertEqual(sorted(word), list(asc))
                            self.assertEqual(asc, desc[::-1])
                    elif g == 1:
                        left, right = x.split()
                        self.assertEqual(a, left.rsplit("/", 1)[0])
                        self.assertEqual(a, right.rsplit("/", 1)[0])
                        self.assertTrue(left.startswith(b) and right.startswith(b))
                        self.assertNotEqual(left[len(b)], right[len(b)])
                    elif g == 2:
                        value, low, high = map(Fraction, (x, a, b))
                        self.assertTrue(low < value < high)
                        self.assertEqual(4 * low, value * 4 // 1)
                        self.assertEqual(4 * (high - low), 1)
                    elif g == 3:
                        start, end = map(Fraction, x.split())
                        self.assertEqual(Fraction(a) + Fraction(b), 360)
                        self.assertEqual((start + Fraction(a)) % 360, end)
                        self.assertEqual((start - Fraction(b)) % 360, end)
                    elif g == 4:
                        self.assertEqual(
                            "".join(
                                c * int(n) for c, n in zip(a, b.split(), strict=True)
                            ),
                            x,
                        )
                        self.assertTrue(all(p != q for p, q in pairwise(a)))
                    elif g == 5:
                        x1, x2 = (part.split() for part in x.split("|"))
                        for p, q, total, product in zip(
                            x1, x2, a.split(), b.split(), strict=True
                        ):
                            self.assertEqual(int(total) - int(p), int(q))
                            self.assertEqual(int(product), int(p) * int(q))
                    elif g == 6:
                        low, high, step = map(int, x.split())
                        inc, dec = (list(map(int, y.split())) for y in (a, b))
                        self.assertEqual(inc[0], low)
                        self.assertEqual(dec[0], high)
                        self.assertTrue(0 <= high - inc[-1] < step)
                        self.assertEqual(len(inc), len(dec))
                        self.assertTrue(
                            all(
                                i + j == low + high
                                for i, j in zip(inc, dec, strict=True)
                            )
                        )
                        self.assertTrue(
                            all(i == low + k * step for k, i in enumerate(inc))
                        )
                    else:
                        left, right = json.loads(x)
                        for answer, first, second in (
                            (a, left, right),
                            (b, right, left),
                        ):
                            merged = json.loads(answer)
                            self.assertEqual(set(merged), set(first) | set(second))
                            for k in merged:
                                self.assertEqual(merged[k], first.get(k, second.get(k)))

    def test_unseen_examples(self):
        for g, (x, a, b) in enumerate(
            (
                ("dog pea", "dgo aep", "ogd pea"),
                ("/left/cup /left/cut", "/left", "/left/cu"),
                ("-4.28", "-4.50", "-4.25"),
                ("338.70 2.15", "23.45", "336.55"),
                ("rrrbbrrzzzz", "rbrz", "3 2 2 4"),
                ("3 8 | 7 -5", "10 3", "21 -40"),
                ("4 11 2", "4 6 8 10", "11 9 7 5"),
                ('[{"b":6,"a":3},{"b":7}]', '{"a":3,"b":6}', '{"a":3,"b":7}'),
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
            (1, 1, "single"),
            (2, 0, "Infinity"),
            (3, 1, "360 1"),
            (3, 0, "NaN 25"),
            (4, 0, ""),
            (5, 1, "1 2 | 4"),
            (6, 0, "1 6 0"),
            (6, 1, "10 3 1"),
            (7, 0, "[{},1]"),
        ):
            with self.subTest(value=x), self.assertRaises(ValueError):
                tools.execute(g, s, x)
