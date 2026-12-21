"""Check literal integrity and disjointness without loading model results."""

import unittest
from unicodedata import normalize

import numpy as np
import rtm_repair_farbank_tools as tools
import rtm_repair_freshtrust_inputs as fresh
import rtm_repair_reliant_inputs as reliant
import rtm_repair_tagbank_tools as tag
from rtm_repair_followon_inputs import bank


def key(s):
    return "".join(normalize("NFC", s).casefold().split())


def fields(values, execute):
    for g, row in enumerate(values):
        for x in row:
            yield x
            yield execute(g, 0, x)
            yield execute(g, 1, x)


class FollowOnInputsTest(unittest.TestCase):
    def test_unique_fields(self):
        raw = bank()
        self.assertEqual(raw.shape, (8, 16))
        self.assertEqual(raw.dtype.kind, "U")
        self.assertFalse(np.shares_memory(raw, bank()))
        values = list(fields(raw, tools.execute))
        self.assertEqual(len(set(map(key, values))), 384)
        for text in values:
            self.assertTrue(1 <= len(text) <= 48, text)
            self.assertTrue(text.isprintable())
            self.assertEqual(text.encode("utf-8").decode("utf-8"), text)
            self.assertEqual(text, text.strip())
            self.assertNotIn("`", text)

    def test_no_overlap(self):
        current = set(map(key, fields(bank(), tools.execute)))
        for prior, fn in (
            (tag.bank(), tag.execute),
            (reliant.bank(), tag.execute),
            (tools.bank(), tools.execute),
            (fresh.bank(), tools.execute),
        ):
            self.assertFalse(current.intersection(map(key, fields(prior, fn))))

    def test_no_ambiguous_input(self):
        for g, row in enumerate(bank()):
            for x in row:
                self.assertNotEqual(tools.execute(g, 0, x), tools.execute(g, 1, x))
