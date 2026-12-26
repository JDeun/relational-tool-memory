"""Verify new notices preserve their bindings under city normalization."""

import re
import unittest

import rtm_repair_memodayanchor_text as anchor
import rtm_repair_memodaycontext_text as context
from rtm_repair_memodayanchor_names import normalize
from rtm_repair_memodaydual_text import _TEST, _TRAIN, bank, places


class TestDualText(unittest.TestCase):
    def test_unchanged_training_and_new_destinations(self):
        self.assertIs(_TRAIN, context._TRAIN)
        self.assertEqual(bank("train"), context.bank("train"))
        self.assertEqual(places("train"), anchor.places("train"))
        self.assertEqual(len(_TEST), 32)
        previous = _TRAIN + context._TEST + anchor._TEST
        for lang in (0, 1):
            old = {name.casefold() for row in previous for name in row[lang]}
            new = [name.casefold() for row in _TEST for name in row[lang]]
            self.assertEqual(len(set(new)), 64)
            self.assertFalse(old.intersection(new))
            for name in new:
                others = old | (set(new) - {name})
                self.assertFalse(any(name in x or x in name for x in others), name)
            patterns = [
                re.sub(r"\W+", "", row[2 + lang].casefold()) for row in previous + _TEST
            ]
            self.assertEqual(len(patterns), len(set(patterns)))
        all_text = (
            bank("train") + bank("test") + anchor.bank("test") + context.bank("test")
        )
        self.assertEqual(len(set(all_text)), len(all_text))
        for fn in (bank, places):
            with self.assertRaises(ValueError):
                fn("unknown")

    def test_crossed_order_and_exact_role_reversal(self):
        for split, families in (("train", _TRAIN), ("test", _TEST)):
            prompts = bank(split)
            pairs = places(split)
            self.assertEqual(len(prompts), len(families) * 8)
            self.assertEqual(len(pairs), len(prompts))
            for lang, roles in enumerate(
                (("Requested Region", "Other Region"), ("대상 지역", "다른 지역"))
            ):
                keep_first = 0
                for i, entry in enumerate(families):
                    names, template = entry[lang], entry[lang + 2]
                    keep_first += template.index("{keep}") < template.index("{normal}")
                    start = i * 8 + lang * 4
                    normalized = []
                    for flip in (0, 1):
                        for target in (0, 1):
                            j = start + 2 * flip + target
                            self.assertEqual(pairs[j], tuple(sorted(names)))
                            raw = prompts[j]
                            self.assertNotRegex(raw, r"[\d{}\n]")
                            self.assertLess(len(raw), 220)
                            self.assertEqual(raw.count(names[target]), 2)
                            self.assertEqual(raw.count(names[1 - target]), 1)
                            self.assertEqual(
                                raw,
                                template.format(
                                    keep=names[flip],
                                    normal=names[1 - flip],
                                    target=names[target],
                                ),
                            )
                            pair = normalize(raw, pairs[j])
                            pos = int(flip != target)
                            # The original particles should survive verbatim.
                            self.assertEqual(
                                pair[0],
                                template.format(
                                    keep=roles[pos],
                                    normal=roles[1 - pos],
                                    target=roles[0],
                                ),
                            )
                            normalized.append(pair)
                    self.assertEqual(normalized[0], normalized[3])
                    self.assertEqual(normalized[1], normalized[2])
                    self.assertEqual(normalized[0], normalized[2][::-1])
                self.assertEqual(keep_first, len(families) // 2)
