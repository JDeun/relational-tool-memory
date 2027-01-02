"""R7285. Independent literal, disjointness and operation checks."""

import unittest
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from itertools import combinations
from math import prod
from pathlib import PurePosixPath

import numpy as np
import rtm_repair_blindpair_tools as blind
import rtm_repair_farbank_tools as far
import rtm_repair_followon_inputs as follow
import rtm_repair_freshtrust_inputs as fresh
import rtm_repair_latepair_tools as late
import rtm_repair_querybank_tools as query
import rtm_repair_queryfit_tools as tools
import rtm_repair_reliant_inputs as reliant
import rtm_repair_repeatlate_tools as repeat
import rtm_repair_reweigh_tools as reweigh
import rtm_repair_tagbank_tools as tag
import rtm_repair_valuelate_tools as value
from test_repair_followon_inputs import fields, key


class QueryFitTools(unittest.TestCase):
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

    def test_disjoint_from_eleven_previous_banks(self):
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
            (reweigh, reweigh.execute),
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
                    self.assertEqual(len(a), len(b))
                    if g == 0:
                        routes = {}
                        for field in x.split():
                            name, minutes, fare = field.split(":")
                            routes[name] = (int(minutes), int(fare))
                        self.assertEqual(len(routes), 4)
                        for index, winner in enumerate((a, b)):
                            best = routes[winner][index]
                            for name, costs in routes.items():
                                if name != winner:
                                    self.assertLess(best, costs[index])
                    elif g == 1:
                        values = list(map(Fraction, x.split()))
                        self.assertEqual(len(a.split()), len(values) - 2)
                        for i, (avg, mid) in enumerate(
                            zip(a.split(), b.split(), strict=True)
                        ):
                            window = values[i : i + 3]
                            self.assertEqual(
                                Fraction(avg) * 10, round(sum(window) * 10 / 3)
                            )
                            self.assertEqual(Fraction(mid), sorted(window)[1])
                    elif g == 2:
                        clock, minutes = x.split()
                        h, m = map(int, clock.split(":"))
                        start = datetime(2024, 2, 29, h, m, tzinfo=UTC)
                        delta = timedelta(minutes=int(minutes))
                        self.assertEqual(a, (start + delta).strftime("%H:%M"))
                        self.assertEqual(b, (start - delta).strftime("%H:%M"))
                    elif g == 3:
                        rules, text = x.split("|")
                        (first, mid), (again, last) = [
                            s.split(">") for s in rules.split()
                        ]
                        self.assertEqual(mid, again)
                        self.assertEqual(a, text.replace(mid, last).replace(first, mid))
                        self.assertEqual(
                            b, "".join(last if c in (first, mid) else c for c in text)
                        )
                    elif g == 4:
                        edges = list(map(int, x.split()))
                        self.assertEqual(
                            int(a), 2 * sum(map(prod, combinations(edges, 2)))
                        )
                        self.assertEqual(int(b), prod(edges))
                    elif g == 5:
                        pattern, *items = x.split()
                        self.assertEqual(len(a.split()), 2)
                        self.assertEqual(len(b.split()), 2)
                        hits = [n for n in items if PurePosixPath(n).match(pattern)]
                        self.assertEqual(a.split(), hits)
                        self.assertEqual(b.split(), [n for n in items if n not in hits])
                    elif g == 6:
                        start, *links = x.split()
                        edges = [link.split(">") for link in links]
                        reach = [(u, z) for u, v in edges for w, z in edges if v == w]
                        self.assertEqual([d for o, d in reach if o == start], [a])
                        self.assertEqual([o for o, d in reach if d == start], [b])
                    else:

                        def axes(box):
                            u, v, w, h = map(int, box.split())
                            return set(range(u, w + 1)), set(range(v, h + 1))

                        left, right = map(axes, x.split("|"))
                        for p, q, inside, outside in zip(
                            left, right, axes(a), axes(b), strict=True
                        ):
                            self.assertSetEqual(p & q, inside)
                            self.assertSetEqual(p | q, outside)

    def test_unseen_examples(self):
        for g, (x, a, b) in enumerate(
            (
                ("train:33:25 bus:45:4 walk:80:0", "train", "walk"),
                ("-1 2 7 6", "2.7 5.0", "2.0 6.0"),
                ("23:59 1442", "00:01", "23:57"),
                ("a>b b>c c>d|abc", "bcd", "ddd"),
                ("2 3 4", "52", "24"),
                ("[AB]*.md A.md B.md a.md A.txt", "A.md B.md", "a.md A.txt"),
                (
                    "서울 전주>대구 부산>강릉 대구>서울 강릉>전주 서울>부산",
                    "강릉",
                    "전주",
                ),
                ("-3 2 4 8|0 -8 6 3", "0 2 4 3", "-3 -8 6 8"),
            )
        ):
            with self.subTest(group=g):
                self.assertEqual(tools.execute(g, 0, x), a)
                self.assertEqual(tools.execute(g, 1, x), b)

    def test_invalid_input(self):
        for g, s, x in (
            (-1, 0, "x"),
            (8, 0, "x"),
            (0, 2, "a:2:5 b:3:9"),
            (0, 1, "a" + chr(96) + ":2:4"),
            (0, 1, "a:12"),
            (0, 0, "xxx:1:-1"),
            (1, 1, "88 7"),
            (1, 0, "0 NaN 2"),
            (2, 0, "24:40 10"),
            (2, 1, "00:21 -3"),
            (3, 1, "a>b a>d|abcd"),
            (3, 0, "ab>c|abcd"),
            (4, 1, "1 0 5"),
            (4, 0, "1 2"),
            (5, 1, "*.png a.png b.png"),
            (5, 0, "??.txt c.tsv"),
            (6, 1, "a b>a c>a d>b"),
            (6, 0, "a a>b"),
            (7, 1, "0 0 0 3|1 0 4 1"),
            (7, 0, "0 0 2 2|2 1 4 4"),
        ):
            with self.subTest(group=g, x=x), self.assertRaises(ValueError):
                tools.execute(g, s, x)
