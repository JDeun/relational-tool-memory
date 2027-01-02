"""Verify language, coverage and orthogonal contrasts in fictional tool reports."""

import re
import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaydory_contrast_cases import ROWS


class ContrastCases(unittest.TestCase):
    def test_distinct_questions_and_reports(self):
        panel = np.asarray(ROWS)
        self.assertEqual(panel.shape, (8, 2, 6))
        self.assertEqual(panel.dtype.kind, "U")
        self.assertEqual(len({"".join(s.casefold().split()) for s in panel.flat}), 96)
        for i, (english, korean) in enumerate(ROWS):
            family = ("API", "MCP", "library", "framework")[i // 2]
            self.assertIn(family, english[0])
            self.assertTrue(all(s.isascii() for s in english))
            self.assertTrue(all(re.search("[가-힣]", s) for s in korean))
            for row in (english, korean):
                for j, sentence in enumerate(row):
                    self.assertEqual(sentence.strip(), sentence)
                    self.assertTrue(sentence.endswith("?" if j < 2 else "."))
                    self.assertNotRegex(sentence, r"(?i)\b(yes|no)\b|^(예|아니요)[. ]")

    def test_each_field_varies_independently(self):
        fields = (
            (
                ("platform 4|4번", "platform 7|7번"),
                ("6 minutes|6분", "18 minutes|18분"),
            ),
            (("meters|미터", "feet|피트"), ("four|네 자리", "six|여섯 자리")),
            (("double-sided|양면", "single-sided|단면"), ("A4", "Letter|레터")),
            (
                ("has a projector|있습니다", "lacks|없습니다"),
                ("16 people|16인실", "8 people|8인실"),
            ),
            (("below|아래", "above|위에"), ("black|검은색", "blue|파란색")),
            (("USD 12", r"12\.50? USD"), (r"12\.50", r"12\.5(?!0)")),
            (("file|파일", "console|콘솔"), ("WARNING", "INFO")),
            (("bottom|하단", "top|상단"), ("below|아래", "beside|옆에")),
        )
        for pair, checks in zip(ROWS, fields, strict=True):
            for row in pair:
                for text, choices in zip(
                    row[2:], product((0, 1), repeat=2), strict=True
                ):
                    with self.subTest(report=text):
                        for field, value in zip(checks, choices, strict=True):
                            self.assertRegex(text, field[value])
                            self.assertNotRegex(text, field[1 - value])


if __name__ == "__main__":
    unittest.main()
