"""Verify the two-key panel is disjoint before and after role substitution."""

import re
import unittest
from collections import Counter

import rtm_repair_memodayanchor_text as anchor
import rtm_repair_memodaycontext_text as context
import rtm_repair_memodaydual_text as dual
from rtm_repair_memodayanchor_names import normalize
from rtm_repair_memodaykeys_text import _TEST, _TRAIN, bank, places


class TestKeysText(unittest.TestCase):
    def test_training_and_distinct_places(self):
        self.assertIs(_TRAIN, context._TRAIN)
        self.assertEqual(bank("train"), context.bank("train"))
        self.assertEqual(places("train"), anchor.places("train"))
        self.assertEqual(len(_TEST), 32)
        previous = _TRAIN + context._TEST + anchor._TEST + dual._TEST
        for lang in (0, 1):
            old = {x.casefold() for row in previous for x in row[lang]}
            new = [x.casefold() for row in _TEST for x in row[lang]]
            self.assertEqual(len(set(new)), 64)
            for name in new:
                if lang == 1:
                    self.assertRegex(name, r"^[가-힣]{3}$")
                for other in old | (set(new) - {name}):
                    self.assertNotIn(name, other)
                    self.assertNotIn(other, name)
            patterns = [
                re.sub(r"\W+", "", row[lang + 2].casefold()) for row in previous + _TEST
            ]
            self.assertEqual(len(set(patterns)), len(patterns))
        for f in (bank, places):
            with self.assertRaises(ValueError):
                f("invalid")

    def test_crossing_and_normalization(self):
        texts, pairs = bank("test"), places("test")
        self.assertEqual((len(texts), len(pairs)), (256, 256))
        self.assertEqual(len(set(texts)), 256)
        for lang, roles in enumerate(
            (("Requested Region", "Other Region"), ("대상 지역", "다른 지역"))
        ):
            keep_first = 0
            for i, row in enumerate(_TEST):
                names, text = row[lang], row[lang + 2]
                left = text.index("{keep}") < text.index("{normal}")
                self.assertEqual(
                    left, row[2].index("{keep}") < row[2].index("{normal}")
                )
                keep_first += left
                for flip in (0, 1):
                    for target in (0, 1):
                        j = 8 * i + 4 * lang + 2 * flip + target
                        self.assertEqual(pairs[j], tuple(sorted(names)))
                        self.assertEqual(
                            texts[j],
                            text.format(
                                keep=names[flip],
                                normal=names[1 - flip],
                                target=names[target],
                            ),
                        )
                        self.assertEqual(texts[j].count(names[target]), 2)
                        self.assertEqual(texts[j].count(names[1 - target]), 1)
                        self.assertNotRegex(texts[j], r"[{}\d\n]")
                        self.assertLess(len(texts[j]), 220)
                        pos = flip ^ target
                        self.assertEqual(
                            normalize(texts[j], pairs[j]),
                            tuple(
                                text.format(
                                    keep=roles[k], normal=roles[1 - k], target=roles[0]
                                )
                                for k in (pos, 1 - pos)
                            ),
                        )
            self.assertEqual(keep_first, 16)
        normalized = Counter(
            normalize(t, p)[0] for t, p in zip(texts, pairs, strict=True)
        )
        self.assertEqual(normalized, Counter(dict.fromkeys(normalized, 2)))
        self.assertEqual(len(normalized), 128)
        for module, split in (
            (anchor, "train"),
            (anchor, "test"),
            (dual, "test"),
            (context, "test"),
        ):
            earlier = module.bank(split)
            self.assertTrue(set(texts).isdisjoint(earlier))
            old_pairs = (
                (
                    tuple(sorted(row[lang]))
                    for row in module._TEST
                    for lang in (0, 1)
                    for _ in range(4)
                )
                if module is context
                else module.places(split)
            )
            for prompt, pair in zip(earlier, old_pairs, strict=True):
                self.assertNotIn(normalize(prompt, pair)[0], normalized)
