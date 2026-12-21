"""Check the new operation pairs using only literal inputs and library calls."""

import unittest

import numpy as np
import rtm_repair_blindpair_tools as blind
import rtm_repair_farbank_tools as far
import rtm_repair_followon_inputs as follow
import rtm_repair_freshtrust_inputs as fresh
import rtm_repair_reliant_inputs as reliant
import rtm_repair_tagbank_tools as tag
from test_repair_followon_inputs import fields, key


class BlindPairToolsTest(unittest.TestCase):
    def test_bank(self):
        values = blind.bank()
        self.assertEqual(values.shape, (8, 20))
        self.assertEqual(values.dtype.kind, "U")
        self.assertFalse(np.shares_memory(values, blind.bank()))
        self.assertEqual(np.shape(blind.NAMES), (8, 2))
        self.assertEqual(len(set(np.ravel(blind.NAMES))), 16)
        texts = list(fields(values, blind.execute))
        self.assertEqual(len(texts), 480)
        self.assertEqual(len(set(map(key, texts))), 480)
        for s in texts:
            self.assertTrue(1 <= len(s) <= 60, s)
            self.assertTrue(s.isprintable())
            self.assertEqual(s.encode("utf-8").decode("utf-8"), s)
            self.assertEqual(s, s.strip())
            self.assertNotIn("`", s)

    def test_no_reuse(self):
        current = set(map(key, fields(blind.bank(), blind.execute)))
        for module, execute in (
            (tag, tag.execute),
            (reliant, tag.execute),
            (far, far.execute),
            (fresh, far.execute),
            (follow, far.execute),
        ):
            with self.subTest(bank=module.__name__):
                previous = fields(module.bank(), execute)
                self.assertEqual(current.intersection(map(key, previous)), set())

    def test_pairs(self):
        for g, row in enumerate(blind.bank()):
            for x in row:
                left, right = (blind.execute(g, side, x) for side in (0, 1))
                self.assertNotEqual(key(left), key(right))
                if g in (3, 7):
                    self.assertEqual(sorted(left), sorted(right))
                if g == 7:
                    lengths = list(map(len, x.split()))
                    self.assertEqual(len(set(lengths)), len(lengths))

    def test_external_examples(self):
        for g, (x, first, second) in enumerate(
            (
                ("2025-01-01T01:05+05:30", "19:35", "04:35"),
                (r"cp 'my drawing' next\ edition", "my drawing", "next edition"),
                ("12.15 -4.06 12.02 -2.67", "-2.67", "12.02"),
                ("whiilnld", "will hind", "hind will"),
                ("The Blue Team", "the-blue-team", "TBT"),
                ("192.0.2.61/28", "192.0.2.48", "192.0.2.63"),
                ("9 3", "84", "504"),
                ("tool log cable", "log tool cable", "cable tool log"),
            )
        ):
            with self.subTest(pair=g):
                self.assertEqual(blind.execute(g, 0, x), first)
                self.assertEqual(blind.execute(g, 1, x), second)

    def test_invalid_input(self):
        for g, side, x in (
            (-1, 0, "x"),
            (8, 0, "x"),
            (1, 2, "cp x y"),
            (0, 0, "2025-01-02T12:00"),
            (1, 1, "mv x y"),
            (2, 1, "9 3 5"),
            (2, 0, "NaN 9"),
            (3, 1, "odd"),
            (4, 0, "a\nb"),
            (5, 1, "192.0.2.1/33"),
            (6, 1, "2 5"),
            (7, 0, "hi`"),
        ):
            with self.subTest(pair=g, value=x), self.assertRaises(ValueError):
                blind.execute(g, side, x)
