"""Validate the fixed English condition layout before tokenization."""

import re
import unittest

from rtm_repair_memofollow_en import TEST, TRAIN


class TestFollowEnglish(unittest.TestCase):
    def test_layout_and_unique_phrasing(self):
        seen = set()
        for panel in (TRAIN, TEST):
            self.assertIsInstance(panel, tuple)
            self.assertEqual(len(panel), 8)
            for family in panel:
                self.assertIsInstance(family, tuple)
                self.assertEqual(len(family), 8)
                for text in family:
                    self.assertEqual(text, " ".join(text.split()))
                    self.assertRegex(text, r"^[A-Z][A-Za-z0-9 ,'’-]+\.$")
                    self.assertNotRegex(
                        text.lower(), r"\b(?:rush|true|false|train|test|0|1)\b"
                    )
                    key = re.sub(r"\W+", "", text.casefold())
                    self.assertNotIn(key, seen)
                    seen.add(key)
        self.assertEqual(len(seen), 128)

    def test_quantity_and_service_bindings(self):
        for family in TRAIN + TEST:
            seven, six = family[:2]
            self.assertRegex(seven.lower(), r"\b(?:7|seven)\b")
            self.assertRegex(six.lower(), r"\b(?:6|six)\b")
            self.assertEqual(
                re.sub(r"\b(?:7|seven)\b", "_", seven.lower()),
                re.sub(r"\b(?:6|six)\b", "_", six.lower()),
            )
            # Parallel wordings differ only in which service they bind.
            for change, partner in zip(family[2:4], family[4:6], strict=True):
                self.assertIn("main", change)
                self.assertEqual(change.replace("main", "partner", 1), partner)
            for condition in family[6:]:
                self.assertNotRegex(
                    condition.lower(), r"\b(?:main|partner|6|7|six|seven)\b"
                )
            self.assertRegex(family[6].lower(), r"\bor\b")
            self.assertRegex(family[7].lower(), r"\b(?:one|single)\b")
