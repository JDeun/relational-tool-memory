"""Check the held-out service requests against both earlier language panels."""

import re
import unittest
from unicodedata import normalize

from rtm_repair_memotopic_text import NORTH, SOUTH
from rtm_repair_memotopicfresh_en import PAIRS as ENGLISH
from rtm_repair_memotopicfresh_ko import PAIRS as KOREAN

CLUES = re.compile(
    r"[\d/\\{}<>]|\b(?:amber|slate|north|south|openapi|mcp|lanes?|quotas?|"
    r"status|old|new|previous|current|latest|historical|preferred|limits?|"
    r"paths?|routes?|capacity|approv(?:e[ds]?|al)|accept(?:ed|ance)?|reject(?:ed|ion)?|denied|"
    r"permitted|allowed|receipt|audit|reversed|first|second|former|latter|"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten)\b|"
    r"승인|거절|반려|허용|한도|수량|할당|상한|경로|상태|선호|신뢰도|"
    r"기존|현재|이전|과거|신규|최신|지금|영수증|북부|남부|첫째|둘째|첫 번째|두 번째|"
    r"(?:^|\s)새\s|"
    r"여섯|일곱|여덟|(?:^|\s)(?:한|두|세|네|다섯|아홉|열)\s*(?:개|건|명|번|쌍)",
    re.IGNORECASE,
)


def canonical(text):
    return re.sub(r"\W", "", normalize("NFKC", text).casefold())


class FreshServiceText(unittest.TestCase):
    def test_language_and_layout(self):
        for language, panel in (("en", ENGLISH), ("ko", KOREAN)):
            self.assertIsInstance(panel, tuple)
            self.assertEqual(len(panel), 16)
            for i, pair in enumerate(panel):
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
                                self.assertLessEqual(len(text.split()), 14)
                            else:
                                self.assertRegex(text, r"^[가-힣]")
                                self.assertNotRegex(text, r"[a-zA-Z]")
                                self.assertLessEqual(len(text), 42)

    def test_unique_and_no_policy_clues(self):
        seen = {
            canonical(t) for pair in NORTH + SOUTH for service in pair for t in service
        }
        self.assertEqual(len(seen), 256)
        for pair in ENGLISH + KOREAN:
            for description, request in pair:
                self.assertNotIn(canonical(description), canonical(request))
                for text in (description, request):
                    with self.subTest(text=text):
                        self.assertNotRegex(text, CLUES)
                        key = canonical(text)
                        self.assertNotIn(key, seen)
                        seen.add(key)
        self.assertEqual(len(seen), 384)
