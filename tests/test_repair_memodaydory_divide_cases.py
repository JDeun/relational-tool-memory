"""Test the unassigned paired-write templates without materializing the panel."""

import re
import unittest
from collections import Counter

from rtm_repair_memodaydory_agree_prepare import _sentences
from rtm_repair_memodaydory_divide_cases import ROWS
from rtm_repair_memodaydory_divide_prepare import _prior_panels, checked_rows
from rtm_repair_memodaydory_toggle_prepare import _increment

TOOLS = (
    ("API", "API"),
    ("MCP", "MCP"),
    ("library", "라이브러리"),
    ("framework", "프레임워크"),
)
DIMENSIONS = {"h": (60, "min"), "min": (60, "s"), "s": (1000, "ms"), "m": (100, "cm")}
OPERATORS = (("less than", "more than"), ("미만", "초과"))
WORDS = (
    (("cheddar", "gouda"), ("체다", "고다")),
    (("green", "blue"), ("녹색", "파란색")),
    (("spiral", "straight line"), ("나선형", "직선형")),
    (("white pieces", "black pieces"), ("흰색 기물", "검은색 기물")),
    (("copper", "silver"), ("구리선", "은선")),
    (("northern", "southern"), ("북쪽", "남쪽")),
    (("Italian", "Portuguese"), ("이탈리아어", "포르투갈어")),
    (("pipe", "plate"), ("파이프", "판재")),
)


class DivideTemplates(unittest.TestCase):
    def test_distinct_questions_and_reports(self):
        earlier = _prior_panels()
        self.assertEqual(len(earlier), 17)
        self.assertEqual(checked_rows().shape, (8, 2, 6))
        texts = _sentences(ROWS)
        self.assertEqual(len(texts), 96)
        self.assertNotIn("", texts)
        for panel in earlier:
            self.assertTrue(texts.isdisjoint(_sentences(panel)))
        self.assertEqual(len(ROWS), 8)
        for i, pair in enumerate(ROWS):
            self.assertEqual(len(pair), 2)
            for lang, row in enumerate(pair):
                self.assertEqual(len(row), 6)
                self.assertIn(TOOLS[i // 2][lang], row[0])
                self.assertTrue(all(q.endswith("?") for q in row[:2]))
                self.assertTrue(all(r.endswith(".") for r in row[2:]))
                for sentence in row:
                    self.assertEqual(bool(re.search("[가-힣]", sentence)), bool(lang))
                    self.assertEqual(sentence.strip(), sentence)

    def test_thresholds_and_attributes(self):
        distribution = Counter()
        for pair, attributes in zip(ROWS, WORDS, strict=True):
            translations = []
            for lang, (row, words) in enumerate(zip(pair, attributes, strict=True)):
                question, categorical, *reports = row
                ops = OPERATORS[lang]
                self.assertEqual(sum(question.count(op) for op in ops), 1)
                gt = ops[1] in question
                amount, unit = re.findall(
                    r"([1-9][0-9]*) (min|h|m|s)(?![A-Za-z])", question
                )[0]
                self.assertEqual(re.findall(r"\d+", question), [amount])
                factor, expected_unit = DIMENSIONS[unit]
                threshold = int(amount) * factor
                self.assertIn(words[0], categorical)
                self.assertNotIn(words[1], categorical)
                self.assertNotRegex(categorical, r"\d")
                values, forms = [], set()
                for index, report in enumerate(reports):
                    value, observed_unit = re.findall(
                        r"([1-9][0-9]*) (min|ms|cm|s)(?![A-Za-z])", report
                    )[0]
                    self.assertEqual(re.findall(r"\d+", report), [value])
                    self.assertEqual(observed_unit, expected_unit)
                    self.assertEqual(report.count(words[index % 2]), 1)
                    self.assertNotIn(words[1 - index % 2], report)
                    forms.add(report.replace(value, "#").replace(words[index % 2], "@"))
                    values.append(int(value))
                    for n in (int(value), int(value) + 1):
                        self.assertEqual(len(str(n)), len(str(threshold)))
                        self.assertGreaterEqual(abs(n - threshold), 10)
                        self.assertEqual((n > threshold) == gt, index < 2)
                    self.assertEqual(
                        _increment(report, lang),
                        ("Report: ", "보고서: ")[lang]
                        + report.replace(value, str(int(value) + 1)),
                    )
                self.assertEqual(len(forms), 1)
                self.assertEqual(values[::2], values[1::2])
                translations.append((unit, gt, threshold, values))
            self.assertEqual(*translations)
            distribution[translations[0][:2]] += 1
        self.assertEqual(
            distribution, Counter((u, b) for u in DIMENSIONS for b in (False, True))
        )

    def test_strict_formula_grammar(self):
        try:
            from rtm_repair_memodaydory_formula_tokens import (
                _operator,
                _quantity,
                normalize,
            )
        except ModuleNotFoundError as error:
            if error.name == "torch":
                self.skipTest("requires torch")
            raise
        for pair in ROWS:
            for lang, (question, other, *reports) in enumerate(pair):
                q = normalize(question)
                boundary = _quantity(q)
                symbol = ">" if OPERATORS[lang][1] in question else "<"
                self.assertEqual(_operator(q, boundary), symbol)
                self.assertEqual(normalize(other), other)
                for report in reports:
                    self.assertEqual(_quantity(report)[2], boundary[2])
                    self.assertEqual(
                        _quantity(_increment(report, lang))[2], boundary[2]
                    )
