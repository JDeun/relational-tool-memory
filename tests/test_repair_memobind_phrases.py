import re
import unittest
from string import Formatter

from rtm_repair_memobind_phrases import TEMPLATES


class MemoBindPhrases(unittest.TestCase):
    def test_unique_bilingual_styles(self):
        self.assertIsInstance(TEMPLATES, tuple)
        self.assertEqual(len(TEMPLATES), 16)
        for pair in TEMPLATES:
            self.assertIsInstance(pair, tuple)
            self.assertEqual(len(pair), 2)
            en, ko = pair
            self.assertTrue(en.isascii())
            self.assertRegex(ko, "[가-힣]")
        # Merely reversing the requested name does not create a new style.
        for language in zip(*TEMPLATES, strict=True):
            skeletons = {text.format(use="X", drop="X") for text in language}
            self.assertEqual(len(skeletons), 16)

    def test_quoted_placeholders_and_order(self):
        for i, pair in enumerate(TEMPLATES):
            expected = ["use", "drop"] if i < 8 else ["drop", "use"]
            for lang, text in enumerate(pair):
                with self.subTest(style=i, language=lang):
                    fields = [
                        (field, spec, conversion)
                        for _, field, spec, conversion in Formatter().parse(text)
                        if field is not None
                    ]
                    self.assertEqual(fields, [(key, "", None) for key in expected])
                    self.assertEqual(text.count('"'), 4)
                    self.assertEqual(re.findall(r'"\{(use|drop)\}"', text), expected)
                    if lang == 1:
                        self.assertNotRegex(text, r'"\{(?:use|drop)\}"\S')

    def test_exchange_changes_only_source_names(self):
        for names in (("Miro", "Luma"), ("길", "바다"), ("Q7", "Nova-3")):
            first, second = names
            rendered = set()
            for pair in TEMPLATES:
                for text in pair:
                    normal = text.format(use=first, drop=second)
                    swapped = text.format(use=second, drop=first)
                    self.assertNotEqual(normal, swapped)
                    self.assertEqual(sorted(normal), sorted(swapped))
                    a, b = normal.split('"'), swapped.split('"')
                    self.assertEqual(a[::2], b[::2])
                    self.assertEqual(a[1::2], b[1::2][::-1])
                    self.assertCountEqual(a[1::2], names)
                    rendered.update((normal, swapped))
            self.assertEqual(len(rendered), 64)
