"""Check bilingual strict comparisons without generating assignments."""

import re
import unittest
from collections import Counter
from decimal import Decimal

from rtm_repair_memodaydory_formula_prepare import TEST, checked_rows

FACTORS = {"h": (60, "min"), "min": (60, "s"), "s": (1000, "ms"), "m": (100, "cm")}
QUANTITY = re.compile(r"([0-9]{1,2}(?:\.[0-9]{1,2})?) (min|h|s|m)(?![A-Za-z])")
REPORT = re.compile(r"([1-9][0-9]*) (min|ms|s|cm)(?![A-Za-z])")

COMPARATORS = ({"more than": 1, "less than": -1}, {"초과": 1, "미만": -1})
CATEGORIES = (
    (("Elm", "Pine"), ("느릅나무", "소나무")),
    (("steel", "concrete"), ("강철", "콘크리트")),
    (("color", "grayscale"), ("컬러", "흑백")),
    (("landscape", "portrait"), ("가로", "세로")),
    (("horizontal", "vertical"), ("수평", "수직")),
    (("local", "remote"), ("로컬", "원격")),
    (("search", "share"), ("검색", "공유")),
    (("ascending", "descending"), ("오름차순", "내림차순")),
)


class FormulaCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = checked_rows().tolist()

    def test_panel_is_bilingual_fresh_and_balanced(self):
        self.assertEqual(TEST, 979401)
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
        for i, (pair, languages) in enumerate(zip(self.rows, CATEGORIES, strict=True)):
            translations = []
            number = i % 2
            for row, (yes, no), operators in zip(
                pair, languages, COMPARATORS, strict=True
            ):
                question, other = row[number], row[1 - number]
                self.assertEqual(sum(question.count(x) for x in operators), 1)
                sign = next(v for op, v in operators.items() if op in question)
                self.assertFalse(any(op in other for op in operators))
                self.assertIn(yes, other)
                self.assertNotIn(no, other)
                self.assertFalse(any(c.isdigit() for c in other))
                amount, unit = self._measurement(question, QUANTITY)
                factor, target = FACTORS[unit]
                threshold = Decimal(amount) * factor
                self.assertGreater(threshold, 0)
                self.assertEqual(threshold, int(threshold))
                reports = row[2:]
                values = []
                categories = []
                templates = set()
                for k, sentence in enumerate(reports):
                    magnitude, name = self._measurement(sentence, REPORT)
                    self.assertEqual(name, target)
                    values.append(int(magnitude))
                    category = no if (k >> number) & 1 else yes
                    self.assertEqual(sentence.count(category), 1)
                    self.assertNotIn(yes if category == no else no, sentence)
                    categories.append(category)
                    templates.add(
                        sentence.replace(magnitude, "#").replace(category, "@")
                    )
                    expected = ((k >> (1 - number)) & 1) == 0
                    self.assertNotEqual(values[-1], threshold)
                    self.assertEqual(sign * (values[-1] - threshold) > 0, expected)
                self.assertEqual(len(templates), 1)
                self.assertEqual(len(set(values)), 2)
                self.assertEqual(len(set(zip(values, categories, strict=True))), 4)
                translations.append((amount, unit, sign, values))
            self.assertEqual(*translations)
            directions[translations[0][1:3]] += 1
        self.assertEqual(directions, Counter((u, d) for u in FACTORS for d in (-1, 1)))
