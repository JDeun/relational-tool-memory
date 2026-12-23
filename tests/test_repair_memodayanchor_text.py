"""The destination pair permits exact masking, including attached particles."""

import re
import unittest
from collections import Counter

import rtm_repair_memodaycontext_text as old
from rtm_repair_memodayanchor_text import _TEST, _TRAIN, bank, places


class AnchorText(unittest.TestCase):
    def test_training_unchanged_and_holdout_disjoint(self):
        self.assertIs(_TRAIN, old._TRAIN)
        self.assertEqual(bank("train"), old.bank("train"))
        self.assertEqual(len(_TEST), 32)
        self.assertEqual(len(set(bank("test"))), 256)
        self.assertFalse(set(bank("test")) & set(old.bank("train") + old.bank("test")))
        for lang in range(2):
            names = [name for entry in _TEST for name in entry[lang]]
            self.assertEqual(len(set(names)), 64)
            previous = _TRAIN + old._TEST
            prior = {name for entry in previous for name in entry[lang]}
            for name in names:
                self.assertFalse(any(p in name or name in p for p in prior))
            patterns = [
                re.sub(r"\W+", "", entry[2 + lang].casefold())
                for entry in previous + _TEST
            ]
            self.assertEqual(len(set(patterns)), len(patterns))
        for method in (bank, places):
            with self.assertRaises(ValueError):
                method("development")

    def test_place_pairs_are_sorted_and_normalization_preserves_particles(self):
        for split, families in (("train", _TRAIN), ("test", _TEST)):
            prompts = bank(split)
            pairs = places(split)
            self.assertEqual(len(prompts), 8 * len(families))
            self.assertEqual(len(prompts), len(pairs))
            self.assertIsInstance(pairs, list)
            first = Counter()
            for i, entry in enumerate(families):
                for lang in (0, 1):
                    names = entry[lang]
                    self.assertNotIn(names[0], names[1])
                    self.assertNotIn(names[1], names[0])
                    pattern = entry[2 + lang]
                    first[
                        lang, pattern.index("{keep}") < pattern.index("{normal}")
                    ] += 1
                    self.assertEqual(re.findall(r"{(\w+)}", pattern)[-1], "target")
                    for flip in (0, 1):
                        for target in (0, 1):
                            row = 8 * i + 4 * lang + 2 * flip + target
                            text = prompts[row]
                            self.assertEqual(pairs[row], tuple(sorted(names)))
                            self.assertEqual(text.count(names[target]), 2)
                            self.assertEqual(text.count(names[1 - target]), 1)
                            self.assertLess(
                                text.rfind(names[1 - target]), text.rfind(names[target])
                            )
                            self.assertNotRegex(text, r"[\d{}\n]")
                            self.assertLessEqual(len(text), 220)
                            replaced = text.replace(names[target], "★").replace(
                                names[1 - target], "☆"
                            )
                            same = target == flip
                            self.assertEqual(
                                replaced,
                                pattern.format(
                                    keep="★" if same else "☆",
                                    normal="☆" if same else "★",
                                    target="★",
                                ),
                            )
            for lang in range(2):
                for keep_first in (True, False):
                    self.assertEqual(first[lang, keep_first], len(families) // 2)
