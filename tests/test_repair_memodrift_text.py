"""Language, format and separation of the third bilingual service panel."""

import unittest

from rtm_repair_memodrift_en import PAIRS as ENGLISH
from rtm_repair_memodrift_ko import PAIRS as KOREAN
from rtm_repair_memotopic_text import NORTH, SOUTH
from rtm_repair_memotopicfresh_en import PAIRS as PREVIOUS_EN
from rtm_repair_memotopicfresh_ko import PAIRS as PREVIOUS_KO
from test_repair_memotopicfresh_text import CLUES, canonical


class DriftText(unittest.TestCase):
    def test_parallel_service_layout(self):
        for language, pairs in (("en", ENGLISH), ("ko", KOREAN)):
            self.assertIsInstance(pairs, tuple)
            self.assertEqual(len(pairs), 16)
            for i, pair in enumerate(pairs):
                with self.subTest(language=language, pair=i):
                    self.assertIsInstance(pair, tuple)
                    self.assertEqual(len(pair), 2)
                    for service in pair:
                        self.assertIsInstance(service, tuple)
                        self.assertEqual(len(service), 2)
                        for text in service:
                            self.assertIsInstance(text, str)
                            self.assertEqual(text, " ".join(text.split()))
                            self.assertRegex(text, r"[.?!]$")
                            if language == "en":
                                self.assertRegex(text, r"^[A-Z]")
                                self.assertTrue(
                                    all(c.isascii() for c in text if c.isalpha())
                                )
                                self.assertLessEqual(len(text.split()), 13)
                            else:
                                self.assertRegex(text, r"^[가-힣]")
                                self.assertTrue(
                                    all("가" <= c <= "힣" for c in text if c.isalpha())
                                )
                                self.assertLessEqual(len(text), 42)

    def test_no_duplicate_sentences_or_control_cues(self):
        prior = NORTH + SOUTH + PREVIOUS_EN + PREVIOUS_KO
        seen = {canonical(s) for pair in prior for service in pair for s in service}
        self.assertEqual(len(seen), 384)
        for pair in ENGLISH + KOREAN:
            for description, request in pair:
                self.assertNotIn(canonical(description), canonical(request))
                for text in (description, request):
                    with self.subTest(text=text):
                        self.assertNotRegex(text, CLUES)
                        self.assertFalse(any(c.isnumeric() for c in text))
                        key = canonical(text)
                        self.assertNotIn(key, seen)
                        seen.add(key)
        self.assertEqual(len(seen), 512)
