"""Test the digit-sensitive templates and marker schedule in memory."""

import re
import unittest
from collections import Counter

from rtm_repair_memodaydory_agree_prepare import _sentences
from rtm_repair_memodaydory_digit_cases import ROWS
from rtm_repair_memodaydory_digit_prepare import (
    TEST,
    _prior_panels,
    checked_rows,
    design,
    materialize,
    variant,
)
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
    (("silk", "cotton"), ("비단", "면")),
    (("wood", "steel"), ("나무", "강철")),
    (("paper", "glass"), ("종이", "유리")),
    (("vase", "bowl"), ("꽃병", "그릇")),
    (("matte", "glossy"), ("무광", "유광")),
    (("comedy", "tragedy"), ("희극", "비극")),
    (("foil", "sabre"), ("플뢰레", "사브르")),
    (("purple", "orange"), ("보라색", "주황색")),
)


class DigitTemplates(unittest.TestCase):
    def test_distinct_questions_and_reports(self):
        earlier = _prior_panels()
        self.assertEqual(len(earlier), 18)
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
        for pair, attributes, code in zip(ROWS, WORDS, design(TEST)[0], strict=True):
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
                    self.assertFalse(value.endswith("9"))
                    self.assertEqual(len(value), len(str(threshold)))
                    if code in (0, 3):
                        self.assertTrue(gt)
                        self.assertEqual(int(value), threshold + int(index < 2))
                    else:
                        for n in (int(value), int(value) + 1):
                            self.assertEqual(len(str(n)), len(str(threshold)))
                            self.assertGreaterEqual(abs(n - threshold), 10)
                            self.assertEqual(
                                n > threshold if gt else n < threshold, index < 2
                            )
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

    def test_marker_and_prefix_counts(self):
        self.assertEqual(TEST, 980501)
        codes, layout = design(TEST)
        records = materialize(checked_rows(), TEST)
        counts = Counter()
        for record, slot in zip(records, layout.ravel(), strict=True):
            code = int(codes[slot // 4])
            language = int(slot % 2)
            q, a, b = variant(record, code, language)
            self.assertEqual(record[0], q)
            self.assertEqual(
                a, _increment(record[1], language) if code in (1, 6) else record[1]
            )
            self.assertEqual(
                b, _increment(record[2], language) if code in (2, 5) else record[2]
            )
            if slot // 2 % 2:
                self.assertNotRegex(q, r"[0-9]")
                counts["signal"] += int(
                    re.sub(r"[0-9]+", "#", a) != re.sub(r"[0-9]+", "#", b)
                )
                continue
            counts["numeric"] += 1
            number, unit = re.findall(r"([0-9]+) (min|h|m|s)(?![A-Za-z])", q)[0]
            threshold = str(int(number) * DIMENSIONS[unit][0])
            left, right = (re.findall(r"[0-9]+", report)[0] for report in (a, b))
            # Only textual comparisons classify the digit prefixes.
            shared = left == right
            adjacent = not shared and bool(left[:-1]) and left[:-1] == right[:-1]
            near = adjacent and left[:-1] != threshold[:-1]
            boundary = adjacent and left[:-1] == threshold[:-1]
            self.assertEqual(shared, code in (4, 7))
            self.assertEqual(near, code in (5, 6))
            self.assertEqual(boundary, code in (0, 3))
            self.assertEqual(left[:-1] != right[:-1], code in (1, 2))
            counts.update(
                shared=int(shared),
                signal=int(not shared),
                near=int(near),
                boundary=int(boundary),
            )
        self.assertEqual(
            counts, Counter(numeric=16, shared=4, signal=24, near=4, boundary=4)
        )
