"""Input and execution invariants only. No role assignment or model scoring."""

import unittest
from unicodedata import normalize

import numpy as np
import rtm_repair_tagbank_tools as tools
from rtm_repair_reliant_inputs import bank


def key(x):
    return "".join(normalize("NFC", x).casefold().split())


def fields(raw):
    for g, row in enumerate(raw):
        for x in row:
            yield x
            for side in (0, 1):
                yield tools.execute(g, side, x)


class ReliantInputsTest(unittest.TestCase):
    def test_two_different_responses_per_input(self):
        raw = bank()
        self.assertEqual(raw.shape, (8, 20))
        self.assertEqual(raw.dtype.kind, "U")
        self.assertFalse(np.shares_memory(raw, bank()))
        for g, row in enumerate(raw):
            with self.subTest(group=g):
                self.assertEqual(len(set(row[:4])), 4)
                self.assertEqual(len(set(row[4:])), 16)
                self.assertTrue(set(row[:4]).isdisjoint(row[4:]))
                for x in row:
                    self.assertNotEqual(tools.execute(g, 0, x), tools.execute(g, 1, x))

    def test_literal_fields(self):
        for text in fields(bank()):
            self.assertTrue(1 <= len(text) <= 40)
            self.assertTrue(text.isprintable())
            self.assertEqual(text, text.strip())
            self.assertNotIn("`", text)
            self.assertEqual(text, text.encode("utf-8").decode("utf-8"))

    def test_old_and_new_tagbank_disjoint(self):
        new = {key(x) for x in fields(bank())}
        self.assertEqual(len(new), 480)
        self.assertTrue(new.isdisjoint(map(key, fields(tools.bank()))))

    def test_no_repeat_of_earlier_inputs(self):
        import rtm_repair_axisprobe_holdout as axis
        import rtm_repair_casewrite_tools as cases
        import rtm_repair_iodelta_bank as base
        import rtm_repair_iodelta_holdout as held
        from rtm_repair_casetransfer_en import IO_EN
        from rtm_repair_casetransfer_ko import IO_KO
        from rtm_repair_unique_inputs import inputs

        new = {key(x) for x in bank().flat}
        for panel in (
            cases.library()[0],
            np.asarray((IO_EN, IO_KO))[..., 0],
            base.SUPPORT,
            base.CALIBRATION,
            held.INPUTS,
            axis.INPUTS,
            inputs(),
        ):
            self.assertTrue(new.isdisjoint(map(key, np.asarray(panel).flat)))
