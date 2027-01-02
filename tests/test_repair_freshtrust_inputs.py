"""Validate only the fixed tools and literals for the fresh panel."""

import unittest
from unicodedata import normalize

import numpy as np
import rtm_repair_farbank_tools as tools
import rtm_repair_reliant_inputs as reliant
import rtm_repair_tagbank_tools as tag
from rtm_repair_freshtrust_inputs import bank


def key(s):
    return "".join(normalize("NFC", s).casefold().split())


def fields(values, execute):
    for g, row in enumerate(values):
        for x in row:
            yield x
            yield execute(g, 0, x)
            yield execute(g, 1, x)


class FreshTrustInputsTest(unittest.TestCase):
    def test_unambiguous(self):
        raw = bank()
        self.assertEqual(raw.shape, (8, 20))
        self.assertEqual(raw.dtype.kind, "U")
        self.assertFalse(np.shares_memory(raw, bank()))
        for g, row in enumerate(raw):
            self.assertTrue(set(row[:4]).isdisjoint(row[4:]))
            for x in row:
                self.assertNotEqual(tools.execute(g, 0, x), tools.execute(g, 1, x))

    def test_clean_distinct_fields(self):
        values = list(fields(bank(), tools.execute))
        self.assertEqual(len(set(map(key, values))), 480)
        for text in values:
            self.assertTrue(1 <= len(text) <= 48, text)
            self.assertTrue(text.isprintable())
            self.assertEqual(text, text.strip())
            self.assertEqual(text, text.encode("utf-8").decode("utf-8"))
            self.assertNotIn("`", text)

    def test_no_shared_inputs_or_outputs(self):
        current = set(map(key, fields(bank(), tools.execute)))
        for older, run in (
            (tools.bank(), tools.execute),
            (tag.bank(), tag.execute),
            (reliant.bank(), tag.execute),
        ):
            self.assertFalse(current.intersection(map(key, fields(older, run))))

    def test_no_earlier_inputs(self):
        import rtm_repair_axisprobe_holdout as axis
        import rtm_repair_casewrite_tools as cases
        import rtm_repair_iodelta_bank as original
        import rtm_repair_iodelta_holdout as holdout
        from rtm_repair_casetransfer_en import IO_EN
        from rtm_repair_casetransfer_ko import IO_KO
        from rtm_repair_unique_inputs import inputs

        current = set(map(key, bank().flat))
        for previous in (
            cases.library()[0],
            np.asarray((IO_EN, IO_KO))[..., 0],
            original.SUPPORT,
            original.CALIBRATION,
            holdout.INPUTS,
            axis.INPUTS,
            inputs(),
        ):
            self.assertFalse(current.intersection(map(key, np.asarray(previous).flat)))
