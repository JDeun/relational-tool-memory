"""Synthetic checks for the fresh R7611 source requests."""

import re
import unittest
from itertools import product
from string import Formatter

import rtm_repair_memobind_phrases as bind
import rtm_repair_memobranch_phrases as branch
import rtm_repair_memocenter_phrases as center
import rtm_repair_memofeedback_phrases as feedback
import rtm_repair_memofit_phrases as fit
import rtm_repair_memofrozen_phrases as frozen
import rtm_repair_memoselect_phrases as selection
import rtm_repair_memosigned_phrases as signed
from rtm_repair_memoprobe_phrases import ALIASES, TEMPLATES


class MemoProbePhrases(unittest.TestCase):
    def test_names_do_not_recur(self):
        earlier = {
            a + b
            for a, b in product(
                ("Mi", "Ta", "Ru", "Se", "Ka", "Vo", "Lo", "Ni"),
                ("za", "vi", "lo", "ru", "ka", "mi", "te", "nu"),
            )
        }
        earlier.update(
            name
            for pair in branch.ALIASES
            + frozen.ALIASES
            + feedback.ALIASES
            + center.ALIASES
            + selection.ALIASES
            + signed.ALIASES
            + fit.ALIASES
            for name in pair
        )
        self.assertEqual(len(earlier), 512)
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
        self.assertTrue(names.isdisjoint(n.casefold() for n in earlier))

    def test_distinct_bilingual_situations_and_order(self):
        self.assertIsInstance(TEMPLATES, tuple)
        self.assertEqual(len(TEMPLATES), 16)
        history = (
            bind.TEMPLATES
            + branch.TEMPLATES
            + frozen.TEMPLATES
            + feedback.TEMPLATES
            + center.TEMPLATES
            + selection.TEMPLATES
            + signed.TEMPLATES
            + fit.TEMPLATES
        )
        for lang in (0, 1):
            forms = {
                pair[lang].format(use="X", drop="X").casefold()
                for pair in history + TEMPLATES
            }
            self.assertEqual(len(forms), 144)
        for pair in TEMPLATES:
            self.assertIsInstance(pair, tuple)
            self.assertEqual(len(pair), 2)
            self.assertTrue(pair[0].isascii())
            self.assertRegex(pair[1], "[가-힣]")
            fields = (
                ["use", "drop"]
                if pair[0].index("{use}") < pair[0].index("{drop}")
                else ["drop", "use"]
            )
            for text in pair:
                self.assertTrue(text.isprintable())
                self.assertEqual(text.strip(), text)
                self.assertEqual(text.count('"'), 4)
                self.assertNotRegex(text, r"['‘’“”「」『』《》]")
                self.assertNotRegex(
                    text.casefold(),
                    r"\b(red|blue|black|white|green|yellow|color|function|slip)\b|빨강|빨간|파랑|파란|색|함수|전표",
                )
                records = [
                    (key, fmt, conv)
                    for _, key, fmt, conv in Formatter().parse(text)
                    if key
                ]
                self.assertEqual(records, [(key, "", None) for key in fields])
                self.assertEqual(
                    re.findall(r'(?<= )"\{(use|drop)\}"(?= )', text), fields
                )

    def test_source_position_balanced_in_subsets(self):
        for lang in (0, 1):
            first = [
                pair[lang].index("{use}") < pair[lang].index("{drop}")
                for pair in TEMPLATES
            ]
            for start in range(0, 16, 4):
                self.assertEqual(sum(first[start : start + 4]), 2)
            for offset in range(4):
                self.assertEqual(sum(first[offset::4]), 2)
            for offset in range(8):
                self.assertEqual(sum(first[offset::8]), 1)

    def test_no_literal_names_or_choice_labels(self):
        names = {name.casefold() for pair in ALIASES for name in pair}
        for pair in TEMPLATES:
            for text in pair:
                body = text.format(use="", drop="")
                self.assertTrue(names.isdisjoint(re.findall("[a-z]+", body.casefold())))
                self.assertNotRegex(body, r"\b[AB]\b|\d|[<>]|정답|선택지")

    def test_counterfactual_alias_and_color_chunks(self):
        # Both prompt builders tokenize each isolated name separately. Only
        # the unchanged first chunk gets a beginning-of-sequence token.
        for names in ALIASES:
            for template in (text for pair in TEMPLATES for text in pair):
                variants = []
                for first, second in (names, names[::-1]):
                    line = template.format(use=first, drop=second)
                    self.assertEqual(line.count(first), 1)
                    self.assertEqual(line.count(second), 1)
                    parts = re.split(r'("[A-Za-z]{4}")', line)
                    self.assertEqual(len(parts), 5)
                    self.assertTrue(parts[0])
                    self.assertCountEqual(parts[1::2], [f'"{n}"' for n in names])
                    variants.append(parts)
                a, b = variants
                self.assertEqual(a[::2], b[::2])
                self.assertEqual(a[1::2], b[1::2][::-1])
                self.assertCountEqual(a, b)
                for colors in (("Red", "Blue"), ("빨강", "파랑")):
                    mapping = dict(zip(names, colors, strict=True))

                    def mapped(chunks, mapping):
                        return [
                            f'"{mapping[c[1:-1]]}"' if j % 2 else c
                            for j, c in enumerate(chunks)
                        ]

                    self.assertCountEqual(mapped(a, mapping), mapped(b, mapping))


if __name__ == "__main__":
    unittest.main()
