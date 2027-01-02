"""Verify crossed destinations and disjoint bilingual shipping templates."""

import re
import unittest
from collections import Counter

from rtm_repair_memodaycontext_text import _TEST, _TRAIN, bank


class ContextText(unittest.TestCase):
    def test_order_and_balance(self):
        for split, families, size in (("train", _TRAIN, 16), ("test", _TEST, 32)):
            prompts = bank(split)
            self.assertIsInstance(prompts, list)
            self.assertEqual(len(families), size)
            self.assertEqual(len(prompts), 8 * size)
            first = Counter()
            for i, (en, ko, en_text, ko_text) in enumerate(families):
                self.assertEqual(
                    en_text.index("{keep}") < en_text.index("{normal}"),
                    ko_text.index("{keep}") < ko_text.index("{normal}"),
                )
                for lang, (names, template) in enumerate(
                    ((en, en_text), (ko, ko_text))
                ):
                    first[
                        lang, template.index("{keep}") < template.index("{normal}")
                    ] += 1
                    self.assertCountEqual(
                        re.findall(r"{(\w+)}", template), ["keep", "normal", "target"]
                    )
                    self.assertGreater(
                        template.index("{target}"),
                        max(template.index("{keep}"), template.index("{normal}")),
                    )
                    for flip in range(2):
                        for target in range(2):
                            value = prompts[8 * i + 4 * lang + 2 * flip + target]
                            self.assertEqual(
                                value,
                                template.format(
                                    target=names[target],
                                    keep=names[flip],
                                    normal=names[1 - flip],
                                ),
                            )
                            self.assertEqual(value.count(names[target]), 2)
                            self.assertEqual(value.count(names[1 - target]), 1)
                            self.assertNotRegex(value, r"[\d{}\n]")
                            self.assertRegex(value, r"[.]$|[?]$")
                            self.assertLess(len(value), 240)
                            # With the same destination, changing the policy
                            # exchanges names but preserves all other words.
                            other = prompts[8 * i + 4 * lang + 2 * (1 - flip) + target]

                            def hide(text, names=names):
                                return text.replace(names[0], "*").replace(
                                    names[1], "*"
                                )

                            self.assertEqual(hide(value), hide(other))
            self.assertEqual(len(first), 4)
            self.assertEqual(set(first.values()), {size // 2})

    def test_heldout_names_and_wording(self):
        names = []
        patterns = []
        for en, ko, english, korean in _TRAIN + _TEST:
            names.extend((*en, *ko))
            for sentence in (english, korean):
                stripped = re.sub(r"{\w+}", "", sentence.lower())
                patterns.append(re.sub(r"\W+", "", stripped))
        self.assertEqual(len(set(names)), 192)
        self.assertEqual(len(set(patterns)), 96)
        self.assertEqual(len(set(bank("train") + bank("test"))), 384)
        with self.assertRaises(ValueError):
            bank("unknown")
