"""Alias isolation and paired token-chunk invariants for the R7521 prompts."""

import re
import unittest
from itertools import product
from string import Formatter

from rtm_repair_memobind_phrases import TEMPLATES as BIND
from rtm_repair_memobranch_phrases import ALIASES as BRANCH_ALIASES
from rtm_repair_memobranch_phrases import TEMPLATES as BRANCH
from rtm_repair_memofrozen_phrases import ALIASES, TEMPLATES


class MemoFrozenPhrases(unittest.TestCase):
    def test_aliases_are_disjoint_from_both_panels(self):
        previous = {name.casefold() for pair in BRANCH_ALIASES for name in pair}
        previous.update(
            a + b
            for a, b in product(
                ("mi", "ta", "ru", "se", "ka", "vo", "lo", "ni"),
                ("za", "vi", "lo", "ru", "ka", "mi", "te", "nu"),
            )
        )
        self.assertEqual(len(previous), 128)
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
        self.assertTrue(names.isdisjoint(previous))

    def test_new_bilingual_stories(self):
        self.assertIsInstance(TEMPLATES, tuple)
        self.assertEqual(len(TEMPLATES), 16)
        for lang in range(2):
            unique = {
                pair[lang].format(use="X", drop="X")
                for pair in BIND + BRANCH + TEMPLATES
            }
            self.assertEqual(len(unique), 48)
        for i, pair in enumerate(TEMPLATES):
            self.assertIsInstance(pair, tuple)
            self.assertEqual(len(pair), 2)
            self.assertTrue(pair[0].isascii())
            self.assertRegex(pair[1], "[가-힣]")
            order = ["use", "drop"] if i < 8 else ["drop", "use"]
            for t in pair:
                self.assertTrue(t.isprintable())
                self.assertEqual(t, t.strip())
                self.assertEqual(t.count('"'), 4)
                self.assertNotRegex(t, r"['‘’“”「」『』《》]")
                self.assertNotRegex(
                    t.casefold(),
                    r"\b(red|blue|color|function|slip)\b|빨강|빨간|파랑|파란|색|함수|전표",
                )
                fields = [
                    (key, spec, conv)
                    for _, key, spec, conv in Formatter().parse(t)
                    if key is not None
                ]
                self.assertEqual(fields, [(key, "", None) for key in order])
                self.assertEqual(re.findall(r'(?<= )"\{(use|drop)\}"(?= )', t), order)

    def test_chunk_exchange_preserves_every_tokenizer_input(self):
        # The prompt builder tokenizes one quoted alias at a time. The initial
        # nonempty chunk receives the start token and does not move.
        for names in ALIASES:
            for pair in TEMPLATES:
                for text in pair:
                    chunks = []
                    for first, second in (names, names[::-1]):
                        line = text.format(use=first, drop=second)
                        self.assertEqual(line.count(first), 1)
                        self.assertEqual(line.count(second), 1)
                        parts = re.split(r'("[A-Za-z]{4}")', line)
                        self.assertEqual(len(parts), 5)
                        self.assertTrue(parts[0])
                        self.assertCountEqual(parts[1::2], [f'"{n}"' for n in names])
                        chunks.append(parts)
                    a, b = chunks
                    self.assertEqual(a[::2], b[::2])
                    self.assertEqual(a[1::2], b[1::2][::-1])
                    self.assertCountEqual(a, b)


if __name__ == "__main__":
    unittest.main()
