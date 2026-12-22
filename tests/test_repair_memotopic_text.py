"""Static checks for bilingual service descriptions and paraphrased requests."""

import re
import unittest

from rtm_repair_memotopic_text import NORTH, SOUTH


class TopicText(unittest.TestCase):
    def test_layout_language_and_length(self):
        for panel in (NORTH, SOUTH):
            self.assertIsInstance(panel, tuple)
            self.assertEqual(len(panel), 32)
            for i, pair in enumerate(panel):
                self.assertIsInstance(pair, tuple)
                self.assertEqual(len(pair), 2)
                for service in pair:
                    self.assertIsInstance(service, tuple)
                    self.assertEqual(len(service), 2)
                    limits = (50, 85) if i < 16 else (30, 55)
                    for text, limit in zip(service, limits, strict=True):
                        with self.subTest(text=text):
                            self.assertIsInstance(text, str)
                            self.assertEqual(text, " ".join(text.split()))
                            self.assertLessEqual(len(text), limit)
                            self.assertRegex(text, r"[.?!]$")
                            if i < 16:
                                self.assertTrue(text.isascii())
                                self.assertRegex(text, r"^[A-Z]")
                            else:
                                self.assertRegex(text, r"^[가-힣]")
                                self.assertNotRegex(text, r"[a-zA-Z]")

    def test_unique_text_without_policy_clues(self):
        forbidden = re.compile(
            r"[\d/\\]|\b(?:amber|slate|north|south|openapi|mcp|lanes?|quotas?|"
            r"status|old|new|previous|current|preferred|limits?|path|route)\b|"
            r"경로|한도|수량|상태|할당|기존|현재|이전|과거|신규|최신|북부|남부|선호",
            re.IGNORECASE,
        )
        seen = set()
        for pair in NORTH + SOUTH:
            for description, request in pair:
                self.assertNotIn(description[:-1].casefold(), request.casefold())
                for text in (description, request):
                    self.assertNotRegex(text, forbidden)
                    key = re.sub(r"\W", "", text.casefold())
                    self.assertNotIn(key, seen)
                    seen.add(key)
        self.assertEqual(len(seen), 256)
