"""Literal and standard library checks only. No model or assignment data."""

import unittest
from collections import Counter
from unicodedata import normalize

import numpy as np
import rtm_repair_farbank_tools as fresh


def key(s):
    return "".join(normalize("NFC", s).casefold().split())


def fields(values, execute):
    for group, row in enumerate(values):
        for x in row:
            yield x
            yield execute(group, 0, x)
            yield execute(group, 1, x)


class FarBankTest(unittest.TestCase):
    def test_unique_fields(self):
        bank = fresh.bank()
        self.assertEqual(np.shape(fresh.NAMES), (8, 2))
        self.assertEqual(bank.shape, (8, 20))
        self.assertEqual(bank.dtype.kind, "U")
        self.assertFalse(np.shares_memory(bank, fresh.bank()))
        strings = list(fields(bank, fresh.execute))
        self.assertEqual(len(set(map(key, strings))), 480)
        for text in strings:
            self.assertTrue(1 <= len(text) <= 48)
            self.assertTrue(text.isprintable())
            self.assertEqual(text, text.encode("utf-8").decode("utf-8"))
            self.assertEqual(text.strip(), text)
            self.assertNotIn("`", text)

    def test_separation_and_composition(self):
        for group, row in enumerate(fresh.bank()):
            for x in row:
                first, second = (fresh.execute(group, s, x) for s in (0, 1))
                self.assertNotEqual(first, second)
                self.assertEqual(Counter(first) == Counter(second), group < 4)

    def test_no_overlap(self):
        import rtm_repair_axisprobe_holdout as axis
        import rtm_repair_casewrite_tools as original
        import rtm_repair_iodelta_bank as prior
        import rtm_repair_iodelta_holdout as hold
        import rtm_repair_reliant_inputs as newer
        import rtm_repair_tagbank_tools as old
        from rtm_repair_casetransfer_en import IO_EN
        from rtm_repair_casetransfer_ko import IO_KO
        from rtm_repair_unique_inputs import inputs

        current = set(map(key, fields(fresh.bank(), fresh.execute)))
        for values in (old.bank(), newer.bank()):
            self.assertTrue(current.isdisjoint(map(key, fields(values, old.execute))))
        for items in (
            *original.library(),
            IO_EN,
            IO_KO,
            prior.SUPPORT,
            prior.CALIBRATION,
            hold.INPUTS,
            axis.INPUTS,
            inputs(),
        ):
            self.assertTrue(current.isdisjoint(map(key, np.asarray(items).flat)))

    def test_external_literals(self):
        examples = (
            ("12:18", "2/3", "3/2"),
            ("ABC/DEF", "DA/EB/FC", "CF/BE/AD"),
            ("cat.paw.pad", "cat/paw.pad", "cat.paw/pad"),
            ("1A 6B E7", "1a6b:e7", "1a:6be7"),
            ("foo", "Zm9v", "MZXW6==="),
            ("Uma Seo <us@dove.test>", "Uma Seo", "us@dove.test"),
            ("4503", "1:15:03", "75.05"),
            ("mew bark mew", "mew", "bark"),
        )
        for g, (x, first, second) in enumerate(examples):
            with self.subTest(group=g):
                self.assertEqual(fresh.execute(g, 0, x), first)
                self.assertEqual(fresh.execute(g, 1, x), second)

    def test_bad_inputs(self):
        for g, side, x in (
            (-1, 1, "aa"),
            (0, 2, "3:2"),
            (8, 0, "word"),
            (0, 0, "5:0"),
            (1, 1, "CAT/GO"),
            (2, 1, "path"),
            (3, 0, "afe"),
            (4, 0, "a\nb"),
            (4, 1, " a"),
            (4, 1, "a`b"),
            (7, 1, "cup mug"),
        ):
            with self.subTest(group=g, x=x), self.assertRaises(ValueError):
                fresh.execute(g, side, x)
