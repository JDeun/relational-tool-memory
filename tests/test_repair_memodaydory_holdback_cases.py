"""Check sentence structure and bilingual correspondence without assigning records."""

import re
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_holdback_prepare as panel
from rtm_repair_memodaydory_holdback_cases import ROWS


class HoldbackCases(unittest.TestCase):
    def test_fresh_bilingual_sentences(self):
        rows = panel.checked_rows()
        self.assertEqual(panel.TEST, 978901)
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
        from rtm_repair_memodaydory_isolate_cases import ROWS as previous

        for source in (ROWS, previous):
            modified = np.asarray(ROWS, dtype="U160")
            modified[-1, 0, 0] = source[0][0][0].upper().replace("?", " !")
            with patch.object(panel, "ROWS", modified), self.assertRaises(ValueError):
                panel.checked_rows()

    def test_each_question_and_both_report_values(self):
        # Each triple names a question cue, its matching observation and the alternative.
        fields = (
            (("3D", "3D", "2D"), ("more than two hours|두 시간을 넘", "135", "95")),
            (
                ("Monday|월요일", "Mondays|월요일", "Tuesdays|화요일"),
                ("free|무료", "free|무료", "charges|유료"),
            ),
            (
                ("email|이메일", "email|이메일", "text message|문자 메시지"),
                ("30", "30", "10"),
            ),
            (
                (
                    "phone numbers|전화번호",
                    "phone number|전화번호",
                    "email address|이메일 주소",
                ),
                ("exact|전체 값", "exact|완전히", "partial|일부만"),
            ),
            (("footer|바닥글", "footer|바닥글", "header|머리글"), ("A5", "A5", "A3")),
            (
                ("first|맨 앞", "first|맨 앞", "last|맨 뒤"),
                ("ascending|오름차순", "low to high|작은 값", "high to low|큰 값"),
            ),
            (
                ("save screenshots|화면을 캡처", "saves|캡처하고", "skips|건너뛰고"),
                ("XML", "XML", "HTML"),
            ),
            (
                ("slide|슬라이드", "slides|슬라이드", "fades|페이드인"),
                (r"less than half|0\.5초보다 짧", "300", "800"),
            ),
        )
        for pair, checks in zip(ROWS, fields, strict=True):
            for row in pair:
                for question, (cue, _, _) in zip(row[:2], checks, strict=True):
                    self.assertRegex(question, cue)
                for report, choices in zip(
                    row[2:], product((0, 1), repeat=2), strict=True
                ):
                    for (_, *options), choice in zip(checks, choices, strict=True):
                        self.assertRegex(report, options[choice])
                        self.assertNotRegex(report, options[1 - choice])


if __name__ == "__main__":
    unittest.main()
