"""Check the English transfer panel against both earlier wording sets."""

import re
import unittest

import rtm_repair_memofollow_en as source
from rtm_repair_memofollowblock_en import TEST


def _key(text):
    return "".join(ch for ch in text.casefold() if ch.isalnum())


class TestFollowBlockEnglish(unittest.TestCase):
    def test_fresh_wording(self):
        prior = {_key(text) for family in source.TRAIN + source.TEST for text in family}
        self.assertIsInstance(TEST, tuple)
        self.assertEqual(len(TEST), 8)
        fresh = set()
        for family in TEST:
            self.assertIsInstance(family, tuple)
            self.assertEqual(len(family), 8)
            for text in family:
                self.assertEqual(text, " ".join(text.split()))
                self.assertRegex(text, r"^[A-Z][A-Za-z0-9 ,'-]+\.$")
                self.assertNotRegex(
                    text.casefold(), r"\b(rush|true|false|0|1|train|test)\b"
                )
                self.assertNotIn(_key(text), prior)
                fresh.add(_key(text))
        self.assertEqual(len(fresh), 64)

    def test_role_order_and_quantities(self):
        for family in TEST:
            self.assertRegex(family[0], r"\b(7|seven)\b")
            self.assertRegex(family[1], r"\b(6|six)\b")
            self.assertEqual(
                re.sub(r"\b(7|seven)\b", "#", family[0]),
                re.sub(r"\b(6|six)\b", "#", family[1]),
            )
            for index, text in enumerate(family):
                self.assertEqual("main service" in text, index in (2, 3, 6, 7))
                self.assertEqual("partner service" in text, index in (4, 5, 6, 7))
                if index >= 2:
                    self.assertNotRegex(text.casefold(), r"\b(6|7|six|seven)\b")
            self.assertRegex(family[6], r"\bor\b")
            self.assertRegex(family[7], r"\b(one|alone|only)\b")
