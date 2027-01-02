"""Audit the mirrored marker convention using the new templates only."""

import re
import unittest
from collections import Counter

from rtm_repair_memodaydory_agree_prepare import _sentences
from rtm_repair_memodaydory_mistake_prepare import materialize
from rtm_repair_memodaydory_recall_prepare import (
    TEST,
    _prior_panels,
    checked_rows,
    design,
    targets,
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
    (("porcelain", "stoneware"), ("자기", "석기")),
    (("singles", "pairs"), ("싱글", "페어")),
    (("brass", "glass"), ("황동", "유리")),
    (("rye flour", "rice flour"), ("호밀가루", "쌀가루")),
    (("eastbound", "westbound"), ("동쪽", "서쪽")),
    (("cotton", "nylon"), ("면직물", "나일론")),
    (("fox", "owl"), ("여우", "부엉이")),
    (("crimson", "ivory"), ("진홍색", "아이보리색")),
)


def number(text):
    (value,) = re.findall(r"[0-9]+", text)
    return value


def normalized_threshold(question):
    (unit,) = re.findall(r"[1-9][0-9]* (min|h|m|s)(?![A-Za-z])", question)
    return str(int(number(question)) * DIMENSIONS[unit][0]), unit


class RecallTemplates(unittest.TestCase):
    def test_unique_and_balanced(self):
        rows = checked_rows()
        self.assertEqual(TEST, 980701)
        self.assertEqual(rows.shape, (8, 2, 6))
        self.assertEqual(len(_prior_panels()), 18)
        texts = _sentences(rows)
        self.assertEqual(len(texts), 96)
        for panel in _prior_panels():
            self.assertTrue(texts.isdisjoint(_sentences(panel)))
        dimensions, families = Counter(), Counter()
        codes, _ = design(TEST)
        for i, pair in enumerate(rows):
            translations = []
            for lang, (question, other, *reports) in enumerate(pair):
                self.assertIn(TOOLS[i // 2][lang], question)
                for sentence in (question, other, *reports):
                    self.assertEqual(bool(re.search("[가-힣]", sentence)), bool(lang))
                    self.assertEqual(sentence.strip(), sentence)
                self.assertTrue(question.endswith("?") and other.endswith("?"))
                self.assertNotRegex(other, r"\d")
                yes, no = WORDS[i][lang]
                self.assertIn(yes, other)
                self.assertNotIn(no, other)
                threshold, unit = normalized_threshold(question)
                below, above = OPERATORS[lang]
                self.assertEqual(question.count(below) + question.count(above), 1)
                gt = above in question
                values = []
                forms = set()
                for j, report in enumerate(reports):
                    self.assertTrue(report.endswith("."))
                    value = number(report)
                    self.assertIn(value + " " + DIMENSIONS[unit][1], report)
                    self.assertEqual(len(value), len(threshold))
                    self.assertNotEqual(value[-1], "9")
                    self.assertEqual(
                        (int(value) > int(threshold))
                        if gt
                        else (int(value) < int(threshold)),
                        j < 2,
                    )
                    attr, absent = (yes, no) if j % 2 == 0 else (no, yes)
                    self.assertEqual(report.count(attr), 1)
                    self.assertNotIn(absent, report)
                    forms.add(report.replace(value, "#").replace(attr, "@"))
                    values.append(int(value))
                self.assertEqual(len(forms), 1)
                self.assertEqual(values[::2], values[1::2])
                if codes[i] in (0, 3):
                    self.assertTrue(gt)
                    self.assertEqual(values[::2], [int(threshold) + 1, int(threshold)])
                else:
                    self.assertTrue(all(abs(n - int(threshold)) >= 10 for n in values))
                translations.append((unit, gt, threshold, values))
            self.assertEqual(*translations)
            dimensions[translations[0][:2]] += 1
            families[i // 2, translations[0][1]] += 1
        self.assertEqual(
            dimensions, Counter((u, b) for u in DIMENSIONS for b in (False, True))
        )
        self.assertEqual(
            families, Counter((i, b) for i in range(4) for b in (False, True))
        )

    def test_marker_reversal_and_groups(self):
        rows = checked_rows()
        codes, layout = design(TEST)
        records = materialize(rows, TEST)
        truth, conflict, english = targets(TEST)
        groups = Counter()
        changes = invariant = 0
        for idx, (record, slot) in enumerate(zip(records, layout.ravel(), strict=True)):
            i, rem = divmod(int(slot), 4)
            q, lang = divmod(rem, 2)
            code = int(codes[i])
            question, a, b = variant(record, code, lang)
            expected_a = _increment(record[1], lang) if code in (2, 5) else record[1]
            expected_b = _increment(record[2], lang) if code in (1, 6) else record[2]
            self.assertEqual(
                (question, a, b), (rows[i, lang, q], expected_a, expected_b)
            )
            self.assertEqual(english.flat[idx], lang == 0)
            left, right = number(a), number(b)
            if q == 0:
                threshold, _ = normalized_threshold(question)
                gt = OPERATORS[lang][1] in question
                answers = [
                    (int(n) > int(threshold) if gt else int(n) < int(threshold))
                    for n in (left, right)
                ]
                if left == right:
                    group = "shared"
                elif left[:-1] and left[:-1] == right[:-1]:
                    group = "boundary" if left[:-1] == threshold[:-1] else "near"
                else:
                    group = "other"
                self.assertIn(
                    code,
                    {
                        "shared": (4, 7),
                        "near": (5, 6),
                        "boundary": (0, 3),
                        "other": (1, 2),
                    }[group],
                )
                groups[group] += 1
                changed = left != right
            else:
                answers = [WORDS[i][lang][0] in report for report in (a, b)]
                changed = a.replace(left, "#") != b.replace(right, "#")
            self.assertEqual(answers, truth.reshape(-1, 2)[idx].tolist())
            unequal = answers[0] != answers[1]
            self.assertEqual(unequal, conflict.flat[idx])
            changes += int(changed)
            invariant += int(changed and not unequal)
        self.assertEqual(groups, Counter(shared=4, near=4, boundary=4, other=4))
        self.assertEqual((changes, invariant), (24, 8))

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
        for pair in checked_rows():
            for lang, (question, other, *reports) in enumerate(pair):
                q = normalize(question)
                boundary = _quantity(q)
                self.assertEqual(
                    _operator(q, boundary),
                    ">" if OPERATORS[lang][1] in question else "<",
                )
                self.assertEqual(normalize(other), other)
                for report in reports:
                    self.assertEqual(_quantity(report)[2], boundary[2])
                    self.assertEqual(
                        _quantity(_increment(report, lang))[2], boundary[2]
                    )
