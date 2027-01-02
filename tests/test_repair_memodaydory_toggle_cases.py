"""Validate unassigned numeric-first templates and the report edit primitive."""

import re
import unittest
from collections import Counter

from rtm_repair_memodaydory_toggle_prepare import (
    TEST,
    _increment,
    _prior_panels,
    checked_rows,
    variant,
)

FACTORS = {"h": (60, "min"), "min": (60, "s"), "s": (1000, "ms"), "m": (100, "cm")}
QUANTITY = re.compile(r"([1-9][0-9]?) (min|h|s|m)(?![A-Za-z])")
REPORT = re.compile(r"([1-9][0-9]*) (min|ms|s|cm)(?![A-Za-z])")

COMPARATORS = ({"more than": 1, "less than": -1}, {"초과": 1, "미만": -1})
CATEGORIES = (
    (("rye flour", "oat flour"), ("호밀가루", "귀리가루")),
    (("slate", "sandstone"), ("점판암", "사암")),
    (("dissolve", "wipe"), ("디졸브", "와이프")),
    (("rooibos", "chamomile"), ("루이보스", "캐모마일")),
    (("amber", "violet"), ("호박색", "보라색")),
    (("lunar", "solar"), ("월식", "일식")),
    (("geology", "botany"), ("지질학", "식물학")),
    (("lagoon", "glacier"), ("석호", "빙하")),
)


class ToggleCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = checked_rows().tolist()

    def test_panel_is_bilingual_fresh_and_balanced(self):
        self.assertEqual(TEST, 980001)
        self.assertEqual(len(_prior_panels()), 15)
        categories = (
            ("API", "API"),
            ("MCP", "MCP"),
            ("library", "라이브러리"),
            ("framework", "프레임워크"),
        )
        for i, pair in enumerate(self.rows):
            for j, row in enumerate(pair):
                self.assertTrue(all(item.endswith("?") for item in row[:2]))
                self.assertTrue(all(item.endswith(".") for item in row[2:]))
                self.assertIn(categories[i // 2][j], " ".join(row[:2]))
                self.assertEqual(bool(re.search("[가-힣]", " ".join(row))), bool(j))

    def _measurement(self, sentence, pattern):
        match = pattern.search(sentence)
        self.assertIsNotNone(match)
        self.assertEqual(re.findall(r"\d+(?:\.\d+)?", sentence), [match[1]])
        self.assertEqual(sentence.count(match[0]), 1)
        return match.groups()

    def test_conversions_and_attribute_cross_product(self):
        directions = Counter()
        for pair, languages in zip(self.rows, CATEGORIES, strict=True):
            translations = []
            for row, (yes, no), operators in zip(
                pair, languages, COMPARATORS, strict=True
            ):
                question, other = row[:2]
                self.assertEqual(sum(question.count(x) for x in operators), 1)
                sign = next(v for op, v in operators.items() if op in question)
                self.assertFalse(any(op in other for op in operators))
                self.assertIn(yes, other)
                self.assertNotIn(no, other)
                self.assertFalse(any(c.isdigit() for c in other))
                amount, unit = self._measurement(question, QUANTITY)
                factor, target = FACTORS[unit]
                threshold = int(amount) * factor
                self.assertGreater(threshold, 0)
                reports = row[2:]
                values = []
                categories = []
                templates = set()
                for k, sentence in enumerate(reports):
                    magnitude, name = self._measurement(sentence, REPORT)
                    self.assertEqual(name, target)
                    values.append(int(magnitude))
                    category = no if k % 2 else yes
                    self.assertEqual(sentence.count(category), 1)
                    self.assertNotIn(yes if category == no else no, sentence)
                    categories.append(category)
                    templates.add(
                        sentence.replace(magnitude, "#").replace(category, "@")
                    )
                    expected = k < 2
                    for value in (values[-1], values[-1] + 1):
                        self.assertGreaterEqual(abs(value - threshold), 10)
                        self.assertEqual(sign * (value - threshold) > 0, expected)
                self.assertEqual(len(templates), 1)
                self.assertEqual(len(set(values)), 2)
                self.assertEqual(len(set(zip(values, categories, strict=True))), 4)
                translations.append((amount, unit, sign, values))
            self.assertEqual(*translations)
            directions[translations[0][1:3]] += 1
        self.assertEqual(directions, Counter((u, d) for u in FACTORS for d in (-1, 1)))

    def test_category_residual_and_increment(self):
        for pair in self.rows:
            for lang, row in enumerate(pair):
                prefix = ("Report: ", "보고서: ")[lang]
                reports = row[2:]
                residual = [REPORT.sub("*", s) for s in reports]
                self.assertEqual(residual[:2], residual[2:])
                self.assertNotEqual(residual[0], residual[1])
                for report in reports:
                    result = _increment(report, lang)
                    old, unit = self._measurement(report, REPORT)
                    self.assertEqual(
                        result, prefix + report.replace(old, str(int(old) + 1))
                    )
                    self.assertEqual(
                        self._measurement(result, REPORT), (str(int(old) + 1), unit)
                    )

    def test_edit_sides_with_fictitious_unassigned_pairs(self):
        for lang, prefix in enumerate(("Report: ", "보고서: ")):
            a, b = "left 99 cm.", "right 45 cm."
            for q in ("Numeric test?", "Category test?"):
                original = (q, a, b)
                for code in (0, 3, 4, 7):
                    self.assertEqual(variant(original, code, lang), original)
                for code in (1, 6):
                    self.assertEqual(
                        variant(original, code, lang), (q, prefix + "left 100 cm.", b)
                    )
                for code in (2, 5):
                    self.assertEqual(
                        variant(original, code, lang), (q, a, prefix + "right 46 cm.")
                    )

    def test_reject_invalid_edits(self):
        for bad in (
            "missing",
            "0 s",
            "02 min",
            "7 s and 7 s",
            "1.5 ms",
            "Report: 1 cm",
        ):
            with self.assertRaises(ValueError):
                _increment(bad, 0)

    def test_formula_token_syntax(self):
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
        for pair in self.rows:
            for lang, (row, names) in enumerate(zip(pair, COMPARATORS, strict=True)):
                question = normalize(row[0])
                target = _quantity(question)
                sign = next(v for k, v in names.items() if k in row[0])
                self.assertEqual(_operator(question, target), ">" if sign == 1 else "<")
                self.assertEqual(normalize(row[1]), row[1])
                for report in row[2:]:
                    self.assertEqual(_quantity(report)[2], target[2])
                    edited = _increment(report, lang)
                    self.assertEqual(_quantity(edited)[2], target[2])
