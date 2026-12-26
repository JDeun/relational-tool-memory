"""Check fictional numeric-first templates without generating trial assignments."""

import re
import unittest
from collections import Counter

from rtm_repair_memodaydory_brief_prepare import (
    TEST,
    _prior_panels,
    _sentences,
    checked_rows,
)

FACTORS = {"h": (60, "min"), "min": (60, "s"), "s": (1000, "ms"), "m": (100, "cm")}
QUANTITY = re.compile(r"([1-9][0-9]?) (min|h|s|m)(?![A-Za-z])")
REPORT = re.compile(r"([1-9][0-9]*) (min|ms|s|cm)(?![A-Za-z])")

COMPARATORS = ({"more than": 1, "less than": -1}, {"초과": 1, "미만": -1})
CATEGORIES = (
    (("celadon green", "ivory white"), ("청자색", "상아색")),
    (("diamond", "pentagon"), ("마름모", "오각형")),
    (("flakes", "pellets"), ("박편", "과립")),
    (("lighthouse", "windmill"), ("등대", "풍차")),
    (("satin stitch", "chain stitch"), ("새틴", "체인")),
    (("Juniper Island", "Cedar Island"), ("향나무섬", "삼나무섬")),
    (("Orion", "Lyra"), ("오리온자리", "거문고자리")),
    (("pneumatic", "hydraulic"), ("공압식", "유압식")),
)


class BriefCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = checked_rows().tolist()

    def test_panel_is_bilingual_fresh_and_balanced(self):
        self.assertEqual(TEST, 979801)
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
                    self.assertNotEqual(values[-1], threshold)
                    self.assertLess(10 * abs(values[-1] - threshold), threshold)
                    self.assertEqual(sign * (values[-1] - threshold) > 0, expected)
                self.assertEqual(len(templates), 1)
                self.assertEqual(len(set(values)), 2)
                self.assertEqual(len(set(zip(values, categories, strict=True))), 4)
                translations.append((amount, unit, sign, values))
            self.assertEqual(*translations)
            directions[translations[0][1:3]] += 1
        self.assertEqual(directions, Counter((u, d) for u in FACTORS for d in (-1, 1)))

    def test_novel_categories_and_report_quantities(self):
        previous = _prior_panels()
        self.assertEqual(len(previous), 14)
        old = {s.casefold() for panel in previous for s in _sentences(panel)}
        historical = {x for item in old for x in REPORT.findall(item)}
        seen_categories = set()
        seen_numbers = set()
        for pair, languages in zip(self.rows, CATEGORIES, strict=True):
            for categories in languages:
                for word in categories:
                    label = word.casefold()
                    self.assertNotIn(label, seen_categories)
                    self.assertFalse(any(label in sentence for sentence in old))
                    seen_categories.add(label)
            for report in pair[0][2::2]:
                quantity = self._measurement(report, REPORT)
                self.assertNotIn(quantity, historical)
                self.assertNotIn(quantity, seen_numbers)
                seen_numbers.add(quantity)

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
            for row, names in zip(pair, COMPARATORS, strict=True):
                question = normalize(row[0])
                target = _quantity(question)
                sign = next(v for k, v in names.items() if k in row[0])
                self.assertEqual(_operator(question, target), ">" if sign == 1 else "<")
                self.assertEqual(normalize(row[1]), row[1])
                self.assertTrue(all(_quantity(s)[2] == target[2] for s in row[2:]))
