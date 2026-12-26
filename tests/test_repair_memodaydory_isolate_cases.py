"""Sentence-only audit of the bilingual panel, independent of pairing."""

import re
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_isolate_prepare as panel
from rtm_repair_memodaydory_isolate_cases import ROWS


class IsolateCases(unittest.TestCase):
    def test_fresh_bilingual_sentences(self):
        rows = panel.checked_rows()
        self.assertEqual(rows.shape, (8, 2, 6))
        np.testing.assert_array_equal(rows, np.asarray(ROWS))
        for i, (english, korean) in enumerate(ROWS):
            family = ("API", "MCP", "library", "framework")[i // 2]
            self.assertIn(family, english[0])
            self.assertTrue(all(s.isascii() for s in english))
            self.assertTrue(all(re.search("[가-힣]", s) for s in korean))
            for language in (english, korean):
                for j, sentence in enumerate(language):
                    self.assertEqual(sentence, sentence.strip())
                    self.assertTrue(sentence.endswith("?" if j < 2 else "."))
                    self.assertNotRegex(sentence, r"(?i)\b(yes|no)\b|^(예|아니요)[. ]")

    def test_repeated_sentence_is_rejected(self):
        from rtm_repair_memodaydory_agree_cases import ROWS as previous

        for source in (ROWS, previous):
            modified = np.asarray(ROWS, dtype="U160")
            modified[-1, 0, 0] = source[0][0][0].upper().replace("?", " !")
            with patch.object(panel, "ROWS", modified), self.assertRaises(ValueError):
                panel.checked_rows()

    def test_two_independent_properties(self):
        fields = (
            (("B6", "C2"), ("belt 3|3번", "belt 8|8번")),
            (("hardcover|양장본", "paperback|페이퍼백"), ("360", "240")),
            (("Shelf A|A 선반", "Shelf D|D 선반"), ("6", "15")),
            (
                ("year|연도", "camera model|기종"),
                ("file size|크기순", "file name|이름순"),
            ),
            (("dotted|점선", "solid|실선"), ("circular|원으로", "square|정사각형")),
            (("MP4", "WebM"), ("720", "1080")),
            (("8080", "9000"), ("Dutch|네덜란드어", "Polish|폴란드어")),
            (
                ("three seconds|3초", "one second|1초"),
                ("center|중앙", "top left|왼쪽 위"),
            ),
        )
        for pair, checks in zip(ROWS, fields, strict=True):
            for row in pair:
                for report, choices in zip(
                    row[2:], product((0, 1), repeat=2), strict=True
                ):
                    with self.subTest(report=report):
                        for values, selected in zip(checks, choices, strict=True):
                            self.assertRegex(report, values[selected])
                            self.assertNotRegex(report, values[1 - selected])


if __name__ == "__main__":
    unittest.main()
