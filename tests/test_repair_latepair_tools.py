"""R7186 visibility, disjointness and independent operation examples."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_blindpair_tools as blind
import rtm_repair_farbank_tools as far
import rtm_repair_followon_inputs as follow
import rtm_repair_freshtrust_inputs as fresh
import rtm_repair_latepair_tools as tools
import rtm_repair_querybank_tools as query
import rtm_repair_reliant_inputs as reliant
import rtm_repair_tagbank_tools as tag
from test_repair_followon_inputs import fields, key


class LatePairTools(unittest.TestCase):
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

    def test_disjoint_from_seven_previous_banks(self):
        current = set(map(key, fields(tools.bank(), tools.execute)))
        for panel, execute in (
            (tag, tag.execute),
            (reliant, tag.execute),
            (far, far.execute),
            (fresh, far.execute),
            (follow, far.execute),
            (blind, blind.execute),
            (query, query.execute),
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
                        self.assertEqual(sorted(a), sorted(b))
                        self.assertEqual(tools.execute(0, 1, a), x[::-1])
                        self.assertEqual(tools.execute(0, 0, b), x[::-1])
                    elif g == 1:
                        self.assertEqual(len(a), len(x.split("/")))
                        self.assertEqual(len(b), len(a))
                    elif g == 2:
                        magnitudes = sorted(abs(float(y)) for y in x.split())
                        self.assertEqual(abs(float(a)), magnitudes[0])
                        self.assertEqual(abs(float(b)), magnitudes[-1])
                    elif g == 3:
                        left, right = map(Fraction, x.split())
                        self.assertEqual(Fraction(a) + Fraction(b), 2 * left)
                        self.assertEqual(Fraction(a) - Fraction(b), 2 * right)
                    elif g == 4:
                        self.assertAlmostEqual(
                            (float(a) - 32) / 1.8, float(x), delta=0.003
                        )
                        self.assertAlmostEqual(
                            1.8 * float(b) + 32, float(x), delta=0.01
                        )
                    elif g == 5:
                        self.assertEqual(len(a.split()), len(b.split()))
                    elif g == 6:
                        left, right = (s.split() for s in x.split("|"))
                        self.assertEqual(a.split(), [w for w in left if w not in right])
                        self.assertEqual(b.split(), [w for w in right if w not in left])
                    else:
                        for answer, order in ((a, "big"), (b, "little")):
                            restored = b"".join(
                                int(n).to_bytes(2, order, signed=True)
                                for n in answer.split()
                            )
                            self.assertEqual(restored, bytes.fromhex(x))

    def test_unseen_examples(self):
        for g, (x, a, b) in enumerate(
            (
                ("abcdefghi", "cbafedihg", "ghidefabc"),
                ("abc/def/ghi", "aei", "ceg"),
                ("-13.8 6.23 12.87", "6.23", "-13.8"),
                ("5/8 2/3", "31/24", "-1/24"),
                ("32", "89.60", "0.00"),
                ('[["cat","dog"],["milk","soup"]]', "cat milk", "dog soup"),
                (
                    "old songs for winter | new songs for spring",
                    "old winter",
                    "new spring",
                ),
                ("80 01 01 FF", "-32767 511", "384 -255"),
            )
        ):
            with self.subTest(group=g):
                self.assertEqual(tools.execute(g, 0, x), a)
                self.assertEqual(tools.execute(g, 1, x), b)

    def test_invalid_input(self):
        for g, s, x in (
            (-1, 0, "abc"),
            (8, 1, "abc"),
            (3, 2, "1/2 1/3"),
            (0, 0, "abcd"),
            (0, 1, "a`b"),
            (1, 1, "abc/de"),
            (2, 0, "1 NaN"),
            (3, 1, "1/2"),
            (4, 0, "Infinity"),
            (5, 1, '[["wet",2]]'),
            (6, 0, "missing separator"),
            (7, 1, "AA 02"),
        ):
            with self.subTest(value=x), self.assertRaises(ValueError):
                tools.execute(g, s, x)
