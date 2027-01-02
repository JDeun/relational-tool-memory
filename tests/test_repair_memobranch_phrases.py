"""Instruction balance and alias boundaries without loading research captures."""

import re
import unittest
from itertools import product
from string import Formatter

from rtm_repair_memobind_phrases import TEMPLATES as PREVIOUS
from rtm_repair_memobranch_phrases import ALIASES, TEMPLATES


class MemoBranchPhrases(unittest.TestCase):
    def test_disjoint_four_letter_aliases(self):
        self.assertIsInstance(ALIASES, tuple)
        self.assertEqual(len(ALIASES), 32)
        names = set()
        for pair in ALIASES:
            self.assertIsInstance(pair, tuple)
            self.assertEqual(len(pair), 2)
            for name in pair:
                self.assertRegex(name, r"^[A-Z][a-z]{3}$")
                names.add(name.casefold())
        self.assertEqual(len(names), 64)
        old = {
            a + b
            for a, b in product(
                ("mi", "ta", "ru", "se", "ka", "vo", "lo", "ni"),
                ("za", "vi", "lo", "ru", "ka", "mi", "te", "nu"),
            )
        }
        self.assertTrue(names.isdisjoint(old))

    def test_independent_bilingual_scenarios(self):
        self.assertIsInstance(TEMPLATES, tuple)
        self.assertEqual(len(TEMPLATES), 16)
        for i, pair in enumerate(TEMPLATES):
            self.assertIsInstance(pair, tuple)
            self.assertEqual(len(pair), 2)
            self.assertTrue(pair[0].isascii())
            self.assertRegex(pair[1], "[가-힣]")
            expected = ["use", "drop"] if i < 8 else ["drop", "use"]
            for t in pair:
                self.assertTrue(t.isprintable())
                self.assertEqual(t, t.strip())
                self.assertEqual(t.count('"'), 4)
                fields = [
                    (key, spec, conv)
                    for _, key, spec, conv in Formatter().parse(t)
                    if key is not None
                ]
                self.assertEqual(fields, [(k, "", None) for k in expected])
                self.assertEqual(
                    re.findall(r'(?<= )"\{(use|drop)\}"(?= )', t), expected
                )
        for language in range(2):
            skeletons = {
                pair[language].format(use="X", drop="X")
                for pair in TEMPLATES + PREVIOUS
            }
            self.assertEqual(len(skeletons), 32)

    def test_only_the_quoted_names_change(self):
        # The source probe splits each quoted four-letter name into its own chunk.
        for first, second in ALIASES:
            for pair in TEMPLATES:
                for text in pair:
                    a = re.split(
                        r'("[A-Za-z]{4}")', text.format(use=first, drop=second)
                    )
                    b = re.split(
                        r'("[A-Za-z]{4}")', text.format(use=second, drop=first)
                    )
                    self.assertEqual(len(a), 5)
                    self.assertEqual(a[::2], b[::2])
                    self.assertEqual(a[1::2], b[1::2][::-1])
                    self.assertCountEqual(a[1::2], [f'"{first}"', f'"{second}"'])
                    self.assertCountEqual(a, b)


if __name__ == "__main__":
    unittest.main()
