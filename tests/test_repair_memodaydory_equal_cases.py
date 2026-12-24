"""Check bilingual measurements independently of the assignment and scoring."""

import re
import unittest
from collections import Counter
from decimal import Decimal

from rtm_repair_memodaydory_equal_prepare import TEST, checked_rows

FACTORS = {"h": (60, "min"), "min": (60, "s"), "s": (1000, "ms"), "m": (100, "cm")}
QUANTITY = re.compile(r"([0-9]{1,2}(?:\.[0-9]{1,2})?) (min|h|s|m)(?![A-Za-z])")
REPORT = re.compile(r"([1-9][0-9]*) (min|ms|s|cm)(?![A-Za-z])")

# Each language has its own literal comparator and category alternatives.
SPECS = (
    (-1, ("less than", "east", "west"), ("보다 짧", "동쪽", "서쪽")),
    (1, ("more than", "PNG", "JPEG"), ("넘게", "PNG", "JPEG")),
    (1, ("taller than", "bronze", "marble"), ("초과", "청동", "대리석")),
    (-1, ("below", "red", "blue"), ("미만", "빨간색", "파란색")),
    (1, ("longer than", "gzip", "zstd"), ("보다 긴", "gzip", "zstd")),
    (-1, ("less than", "tap", "swipe"), ("보다 짧", "탭", "스와이프")),
    (-1, ("under", "sand", "grass"), ("미만", "모래", "잔디")),
    (1, ("greater than", "parallel", "series"), ("초과", "병렬", "순차")),
)


class EqualCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = checked_rows().tolist()

    def test_panel_is_bilingual_fresh_and_balanced(self):
        self.assertEqual(TEST, 979301)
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
        for i, (pair, spec) in enumerate(zip(self.rows, SPECS, strict=True)):
            sign, *languages = spec
            translations = []
            number = i % 2
            for row, (comparator, yes, no) in zip(pair, languages, strict=True):
                question, other = row[number], row[1 - number]
                self.assertIn(comparator, question)
                self.assertIn(yes, other)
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
                translations.append((amount, unit, values))
            self.assertEqual(*translations)
            directions[translations[0][1], sign] += 1
        self.assertEqual(directions, Counter((u, d) for u in FACTORS for d in (-1, 1)))
