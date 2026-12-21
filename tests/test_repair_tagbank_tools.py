import unicodedata
import unittest
from collections import Counter

import numpy as np
from rtm_repair_tagbank_tools import NAMES, bank, execute


class TagBankTest(unittest.TestCase):
    def test_complete_bank(self):
        raw = bank()
        self.assertEqual(np.shape(NAMES), (8, 2))
        self.assertEqual(raw.shape, (8, 20))
        self.assertEqual(raw.dtype.kind, "U")
        self.assertFalse(np.shares_memory(raw, bank()))
        seen = set()
        for group, row in enumerate(raw):
            for x in row:
                a, b = [execute(group, i, x) for i in range(2)]
                self.assertEqual(Counter(a) == Counter(b), group in (0, 1, 2, 7))
                for value in (x, a, b):
                    self.assertNotIn(value, seen)
                    seen.add(value)
                    self.assertTrue(value.isprintable())
                    self.assertEqual(value.encode("utf-8").decode("utf-8"), value)
                    self.assertNotIn("`", value)
                    self.assertEqual(value, value.strip())
                    self.assertTrue(1 <= len(value) <= 40)
        self.assertEqual(len(seen), 480)

    def test_new_inputs(self):
        import rtm_repair_axisprobe_holdout as axis
        import rtm_repair_casewrite_tools as tools
        import rtm_repair_iodelta_bank as base
        import rtm_repair_iodelta_holdout as held
        from rtm_repair_casetransfer_en import IO_EN
        from rtm_repair_casetransfer_ko import IO_KO
        from rtm_repair_unique_inputs import inputs

        def normalized(values):
            return {
                "".join(unicodedata.normalize("NFC", x).casefold().split())
                for x in np.asarray(values).flat
            }

        new = normalized(bank())
        self.assertEqual(len(new), 160)
        for older in (
            tools.library()[0],
            np.asarray((IO_EN, IO_KO))[..., 0],
            base.SUPPORT,
            base.CALIBRATION,
            held.INPUTS,
            axis.INPUTS,
            inputs(),
        ):
            self.assertFalse(new.intersection(normalized(older)))

    def test_operation_order_on_unlisted_inputs(self):
        cases = (
            ("2020-05-16", "05/16/2020", "16/05/2020"),
            ("red grey green", "grey green red", "green red grey"),
            ("192.0.2.5", "c0000205", "050200c0"),
            ("archive/city.v1.zip", "city.v1.zip", "city.v1"),
            ("c+d e/f", "c%2Bd%20e%2Ff", "c%2Bd+e%2Ff"),
            ("V7G86", "VG", "786"),
            ("bike & car &lt; bus", "bike &amp; car &amp;lt; bus", "bike & car < bus"),
            ("U7T3", "0000U7T3", "U7T30000"),
        )
        for group, (x, a, b) in enumerate(cases):
            with self.subTest(group=group):
                self.assertEqual((execute(group, 0, x), execute(group, 1, x)), (a, b))

    def test_reject_malformed_fields(self):
        for group, side in ((-1, 0), (8, 1), (3, 2), (1, -1)):
            with self.assertRaises(ValueError):
                execute(group, side, "text")
        for value in ("", " space", "space ", "a\tb", "a\nb", "a`b", "\ud800"):
            with self.assertRaises(ValueError):
                execute(7, 1, value)
        with self.assertRaises(ValueError):
            execute(6, 1, "a&#10;b")
