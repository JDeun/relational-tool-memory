"""R7300. Check equal-length tool outputs and independent operation semantics."""

import ast
import math
import unittest
from fractions import Fraction
from itertools import accumulate, pairwise

import numpy as np
import rtm_repair_blindpair_tools as blind
import rtm_repair_farbank_tools as far
import rtm_repair_followon_inputs as follow
import rtm_repair_freshtrust_inputs as fresh
import rtm_repair_grounded_tools as tools
import rtm_repair_latepair_tools as late
import rtm_repair_querybank_tools as query
import rtm_repair_queryfit_tools as queryfit
import rtm_repair_reliant_inputs as reliant
import rtm_repair_repeatlate_tools as repeat
import rtm_repair_reweigh_tools as reweigh
import rtm_repair_tagbank_tools as tag
import rtm_repair_valuelate_tools as value
from test_repair_followon_inputs import fields, key


def _walk(node, post):
    if isinstance(node, ast.Name):
        return node.id
    first, second = (_walk(child, post) for child in node.args)
    return first + second + node.func.id if post else first + node.func.id + second


class GroundedTools(unittest.TestCase):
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

    def test_disjoint_from_twelve_previous_banks(self):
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
            (queryfit, queryfit.execute),
        ):
            with self.subTest(bank=panel.__name__):
                previous = set(map(key, fields(panel.bank(), execute)))
                self.assertEqual(current & previous, set())

    def test_matched_lengths_and_direction_balance(self):
        for g, row in enumerate(tools.bank()):
            pairs = [tuple(tools.execute(g, s, x) for s in (0, 1)) for x in row]
            for x, (a, b) in zip(row, pairs, strict=True):
                with self.subTest(group=g, text=x):
                    self.assertEqual(len(a), len(b))
                    self.assertEqual(len({key(x), key(a), key(b)}), 3)
                    self.assertEqual(sum(map(str.isdigit, a)), sum(map(str.isdigit, b)))
            self.assertEqual(sum(a < b for a, b in pairs[:4]), 2)
            self.assertEqual(sum(a < b for a, b in pairs[4:]), 8)
            if g == 1:
                for side in range(2):
                    positions = [
                        [field.split(":")[0] for field in x.split()].index(pair[side])
                        for x, pair in zip(row, pairs, strict=True)
                    ]
                    self.assertEqual(sorted(positions), sorted(list(range(1, 6)) * 4))

    def test_analytical_properties(self):
        for g, row in enumerate(tools.bank()):
            for x in row:
                with self.subTest(group=g, text=x):
                    a, b = (tools.execute(g, s, x) for s in (0, 1))
                    if g == 0:
                        pivot, point = (
                            [int(n) for n in text.split()] for text in x.split("|")
                        )
                        for axis, y in enumerate((a, b)):
                            actual = list(map(int, y.split()))
                            self.assertEqual(
                                actual[axis] + point[axis], 2 * pivot[axis]
                            )
                            self.assertEqual(actual[1 - axis], point[1 - axis])
                    elif g == 1:
                        samples = [field.split(":") for field in x.split()]
                        move = {
                            v[0]: int(v[1]) - int(u[1]) for u, v in pairwise(samples)
                        }
                        for label, value in move.items():
                            if label != a:
                                self.assertLess(value, move[a])
                            if label != b:
                                self.assertGreater(value, move[b])
                        self.assertLess(move[b], 0)
                        self.assertGreater(move[a], 0)
                    elif g == 2:
                        digits, letters = x.split("|")
                        self.assertEqual(tools.execute(2, 1, digits + "|" + a), letters)
                        self.assertEqual(tools.execute(2, 0, digits + "|" + b), letters)
                        for i, digit in enumerate(digits):
                            self.assertEqual(a[i], letters[int(digit) - 1])
                            self.assertEqual(b[int(digit) - 1], letters[i])
                    elif g == 3:
                        left, right = map(bytes.fromhex, x.split())
                        for l, r, u, v in zip(
                            left, right, bytes.fromhex(a), bytes.fromhex(b), strict=True
                        ):
                            self.assertEqual(u, round((2 * l + r) / 3))
                            self.assertEqual(v, round((l + 2 * r) / 3))
                            self.assertEqual(u + v, l + r)
                    elif g == 4:
                        start, width, *sales = map(int, x.split())
                        sums = [0, *accumulate(sales)]
                        by_hour = {
                            (start + i) % 24: sums[i + width] - sums[i]
                            for i in range(len(sales) + 1 - width)
                        }
                        for text, want in (
                            (a, max(by_hour.values())),
                            (b, min(by_hour.values())),
                        ):
                            begin, end = map(int, text.split("-"))
                            self.assertEqual((end - begin) % 24, width)
                            self.assertEqual(by_hour[begin], want)
                            self.assertEqual(
                                sum(s == want for s in by_hour.values()), 1
                            )
                    elif g == 5:
                        compass = "NESW"
                        for step, flip, undo in zip(x, a, reversed(b), strict=True):
                            self.assertEqual(flip, undo)
                            self.assertEqual(
                                (compass.index(step) - compass.index(flip)) % 4, 2
                            )
                    elif g == 6:
                        tree = ast.parse(str(x), mode="eval").body
                        self.assertEqual(a, _walk(tree, False))
                        self.assertEqual(b, _walk(tree, True))
                    else:
                        total, percent, fixed = map(int, x.split())
                        self.assertEqual(
                            total - int(a), math.floor(Fraction(percent * total, 100))
                        )
                        self.assertEqual(total - int(b), fixed)

    def test_unseen_inputs(self):
        for g, (x, a, b) in enumerate(
            (
                ("0 0|-2 4", "2 4", "-2 -4"),
                ("가:2 나:5 다:-1 라:3", "라", "다"),
                ("231|MNO", "NOM", "OMN"),
                ("000000 FFFFFF", "555555", "AAAAAA"),
                ("23 2 7 4 1 2", "23-01", "01-03"),
                ("NEES", "SWWN", "NWWS"),
                ("A(B,C(D,E))", "BADCE", "BDECA"),
                ("109 33 10", "74", "99"),
            )
        ):
            with self.subTest(group=g):
                self.assertEqual(tools.execute(g, 0, x), a)
                self.assertEqual(tools.execute(g, 1, x), b)

    def test_invalid_inputs(self):
        for g, s, x in (
            (-1, 0, "x"),
            (8, 1, "x"),
            (1, 2, "a:4 b:2 c:5"),
            (0, 0, "x" + chr(96)),
            (0, 0, "1 2 3|4 5"),
            (0, 1, "1 2|3"),
            (1, 0, "a:4 b:3 c:4 b:8"),
            (1, 0, "a:2 b:4 c:3 d:5"),
            (1, 1, "a:2 b:4"),
            (2, 0, "113|cat"),
            (2, 1, "1234|cat"),
            (2, 0, "120|cat"),
            (3, 1, "#000000 FFFFFF"),
            (3, 0, "00ZZZZ FFFFFF"),
            (4, 0, "24 2 7 4 2"),
            (4, 1, "04 2 0 1 0"),
            (4, 0, "2 -1 4 7 2"),
            (4, 0, "0 0"),
            (5, 0, "SWAN"),
            (5, 1, ""),
            (6, 0, "A(B,C"),
            (6, 1, "AB(C,D)"),
            (6, 0, "A(B,C,D)"),
            (6, 0, "A(B,)"),
            (7, 0, "50 101 15"),
            (7, 1, "50 10 95"),
        ):
            with self.subTest(group=g, text=x), self.assertRaises(ValueError):
                tools.execute(g, s, x)
