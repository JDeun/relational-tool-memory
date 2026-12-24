"""Check both properties of the fictional reports before any pairing."""

import re
import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaydory_route_cases import ROWS

# Each pair of expressions distinguishes one property in either language.
PROPERTIES = (
    (("milliseconds|밀리초", "microseconds|마이크로초"), ("15", "90")),
    ((" fr", " de"), ("600", "120")),
    (("design team|디자인팀", "support team|지원팀"), ("high|높", "low|낮")),
    (("Markdown|마크다운", "PDF"), ("title|제목순", "creation date|작성일순")),
    (("YYYY[/-]MM", "DD[/-]MM"), ("/", "-")),
    (("48", "32"), ("24", "16")),
    (("gzip", "Brotli"), ("45", "15")),
    (("Six|6개", "Three|3개"), ("two retries|두 번", "one retry|한 번")),
)


class RouteCases(unittest.TestCase):
    def test_layout_and_vocabulary(self):
        entries = np.asarray(ROWS)
        self.assertEqual(entries.shape, (8, 2, 6))
        self.assertEqual(entries.dtype.kind, "U")
        self.assertEqual(
            len({s.casefold().strip() for s in entries.flat}), entries.size
        )
        for category, pair in zip(
            ("API", "MCP", "library", "framework"),
            entries.reshape(4, 2, 2, 6),
            strict=True,
        ):
            for english, korean in pair:
                self.assertIn(category, english[0])
                for language in (english, korean):
                    for i, sentence in enumerate(language):
                        self.assertEqual(sentence, sentence.strip())
                        self.assertTrue(sentence.endswith("?" if i < 2 else "."))
                        self.assertNotRegex(
                            sentence, r"(?i)\b(?:yes|no)\b|^(?:예|아니요)[. ]"
                        )
                self.assertTrue(all(s.isascii() for s in english))
                self.assertTrue(all(re.search("[가-힣]", s) for s in korean))

    def test_independent_fields_in_both_languages(self):
        for case, (languages, fields) in enumerate(zip(ROWS, PROPERTIES, strict=True)):
            for language in languages:
                combinations = product((0, 1), repeat=2)
                for report, combination in zip(language[2:], combinations, strict=True):
                    with self.subTest(case=case, report=report):
                        for choices, index in zip(fields, combination, strict=True):
                            self.assertRegex(report, choices[index])
                            self.assertNotRegex(report, choices[1 - index])


if __name__ == "__main__":
    unittest.main()
