"""Static checks of fictional paired sentences, without any assignment generation."""

import re
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_agree_prepare as panel
from rtm_repair_memodaydory_agree_cases import ROWS


class AgreeCases(unittest.TestCase):
    def test_new_bilingual_text(self):
        rows = panel.checked_rows()
        self.assertEqual(rows.shape, (8, 2, 6))
        np.testing.assert_array_equal(rows, np.asarray(ROWS))
        for i, (english, korean) in enumerate(ROWS):
            category = ("API", "MCP", "library", "framework")[i // 2]
            self.assertIn(category, english[0])
            self.assertTrue(all(s.isascii() for s in english))
            self.assertTrue(all(re.search("[가-힣]", s) for s in korean))
            for group in (english, korean):
                for j, sentence in enumerate(group):
                    self.assertEqual(sentence.strip(), sentence)
                    self.assertTrue(sentence.endswith("?" if j < 2 else "."))
                    self.assertNotRegex(sentence, r"(?i)\b(yes|no)\b|^(예|아니요)[. ]")

    def test_reject_reuse_even_with_changed_case_and_punctuation(self):
        from rtm_repair_memodaydory_contrast_cases import ROWS as previous

        for source in (ROWS, previous):
            changed = np.asarray(ROWS, dtype="U160")
            changed[-1, 0, 0] = source[0][0][0].upper().replace("?", " !")
            with patch.object(panel, "ROWS", changed), self.assertRaises(ValueError):
                panel.checked_rows()

    def test_both_attributes_in_all_four_reports(self):
        fields = (
            (("28", "12"), ("east|동쪽", "west|서쪽")),
            (("9 AM|오전 9시", "3 PM|오후 3시"), (r"2\.6", r"1\.4")),
            (
                ("French|프랑스어", "German|독일어"),
                ("Japanese|일본어", "Italian|이탈리아어"),
            ),
            (("100", "250"), ("price|가격순", "name|이름순")),
            (("right-aligned|오른쪽", "left-aligned|왼쪽"), ("80", "120")),
            (("in red|빨간색", "in blue|파란색"), ("dash|대시", "digit 0|숫자 0")),
            (("60", "90"), ("sync is on|켜져", "sync is off|꺼져")),
            (("20", "5"), ("cloud|클라우드", "local disk|로컬 디스크")),
        )
        for languages, checks in zip(ROWS, fields, strict=True):
            for row in languages:
                for report, which in zip(
                    row[2:], product((0, 1), repeat=2), strict=True
                ):
                    with self.subTest(report=report):
                        for values, index in zip(checks, which, strict=True):
                            self.assertRegex(report, values[index])
                            self.assertNotRegex(report, values[1 - index])


if __name__ == "__main__":
    unittest.main()
