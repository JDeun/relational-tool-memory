"""Sentence checks and aggregate coverage without generating prompts or labels."""

import re
import unittest
from collections import Counter
from fractions import Fraction
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_unit_prepare as panel
from rtm_repair_memodaydory_unit_cases import ROWS

UNITS = {"h": ("min", 60), "min": ("s", 60), "s": ("ms", 1000), "m": ("cm", 100)}
NUMBER = r"[0-9]+(?:\.[0-9]+)?"
QUANTITY = re.compile(rf"(?<![\w.+-])({NUMBER}) (min|cm|ms|s|m|h)(?![a-zA-Z0-9])")
FIELDS = (
    ("north|북쪽", "north|북쪽", "south|남쪽"),
    ("JSON", "JSON", "XML"),
    ("Italian|이탈리아어", "Italian|이탈리아어", "Swedish|스웨덴어"),
    ("oak|참나무", "oak|참나무", "pine|소나무"),
    ("left|왼쪽", "left|왼쪽", "right|오른쪽"),
    ("reuse|재사용", "enabled|켜져", "disabled|꺼져"),
    ("east|동쪽", "east|동쪽", "west|서쪽"),
    ("Sundays|일요일", "Sundays|일요일", "Tuesdays|화요일"),
)


class UnitCases(unittest.TestCase):
    def test_mixed_numeric_coverage(self):
        from rtm_repair_memodaydory_mistake_prepare import design

        # Only the presence of each condition matters. Do not inspect pair order.
        self.assertEqual(panel.TEST, 979201)
        numeric_conflict = design(panel.TEST)[0] // 4 == np.arange(8) % 2
        self.assertTrue(numeric_conflict.any() and not numeric_conflict.all())

    def test_new_panel(self):
        rows = panel.checked_rows()
        self.assertEqual(rows.shape, (8, 2, 6))
        np.testing.assert_array_equal(rows, np.asarray(ROWS))
        for i, (english, korean) in enumerate(ROWS):
            self.assertIn(("API", "MCP", "library", "framework")[i // 2], english[0])
            self.assertTrue(all(s.isascii() for s in english))
            self.assertTrue(all(re.search("[가-힣]", s) for s in korean))
            for language in (english, korean):
                for j, sentence in enumerate(language):
                    self.assertEqual(sentence, sentence.strip())
                    self.assertTrue(sentence.endswith("?" if j < 2 else "."))
                    self.assertNotRegex(
                        sentence,
                        r"(?i)\b(yes|no|hours?|minutes?|seconds?|milliseconds?|meters?|centimeters?)\b|^(예|아니요)[. ]",
                    )

    def test_reuse_guard(self):
        from rtm_repair_memodaydory_holdback_cases import ROWS as previous

        for source in (ROWS, previous):
            changed = np.asarray(ROWS, dtype="U160")
            changed[-1, 0, 0] = source[0][0][0].upper().replace("?", " !")
            with patch.object(panel, "ROWS", changed), self.assertRaises(ValueError):
                panel.checked_rows()

    def quantity(self, sentence):
        self.assertEqual(len(re.findall(NUMBER, sentence)), 1)
        number, unit = QUANTITY.search(sentence).groups()
        self.assertGreater(Fraction(number), 0)
        return number, unit

    def test_crossed_attributes_and_exact_unit_conversions(self):
        balance = Counter()
        notation = Counter()
        for i, ((english, korean), (cue, *choices)) in enumerate(
            zip(ROWS, FIELDS, strict=True)
        ):
            q = i % 2
            threshold, unit = self.quantity(english[q])
            self.assertEqual(self.quantity(korean[q]), (threshold, unit))
            target, factor = UNITS[unit]
            boundary = Fraction(threshold) * factor
            self.assertEqual(boundary.denominator, 1)
            greater = "more than" in english[q]
            self.assertNotEqual(greater, "less than" in english[q])
            self.assertIn(
                ("more than " if greater else "less than ") + threshold + " " + unit,
                english[q],
            )
            self.assertIn(unit + ("보다 긴" if greater else "보다 짧"), korean[q])
            balance[unit, greater] += 1
            notation[unit, "." in threshold] += 1
            seen = {True: set(), False: set()}
            for language in (english, korean):
                self.assertNotRegex(language[1 - q], r"\d")
                self.assertRegex(language[1 - q], cue)
                for report, flags in zip(
                    language[2:], product((True, False), repeat=2), strict=True
                ):
                    number, observed_unit = self.quantity(report)
                    self.assertEqual(observed_unit, target)
                    observed = Fraction(number)
                    self.assertNotEqual(observed, boundary)
                    self.assertEqual(
                        observed > boundary if greater else observed < boundary,
                        flags[q],
                    )
                    seen[flags[q]].add(number)
                    match, alternative = choices if flags[1 - q] else reversed(choices)
                    self.assertRegex(report, match)
                    self.assertNotRegex(report, alternative)
            self.assertTrue(all(len(values) == 1 for values in seen.values()))
        self.assertEqual(balance, Counter(product(UNITS, (True, False))))
        self.assertEqual(notation, Counter(product(UNITS, (True, False))))


if __name__ == "__main__":
    unittest.main()
