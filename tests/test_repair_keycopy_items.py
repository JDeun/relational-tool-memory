import unittest

from rtm_repair_keycopy_items import ITEMS
from rtm_repair_keyuse_items import ITEMS as PREVIOUS


class KeyCopyItems(unittest.TestCase):
    def test_bilingual_layout_and_calibration(self):
        self.assertIsInstance(ITEMS, tuple)
        self.assertEqual(ITEMS[:8], PREVIOUS[:8])
        self.assertEqual(len(ITEMS[8:]), 32)
        for i, pair in enumerate(ITEMS):
            with self.subTest(pair=i):
                self.assertIsInstance(pair, tuple)
                self.assertEqual(len(pair), 2)
                for row in pair:
                    self.assertIsInstance(row, tuple)
                    self.assertEqual(len(row), 4)
                    self.assertEqual(len(set(row)), 4)

    def test_unique_names_and_uses(self):
        for lang in (0, 1):
            for fields in (slice(0, 2), slice(2, 4)):
                with self.subTest(language=lang, fields=fields):
                    old = {s for pair in PREVIOUS for s in pair[lang][fields]}
                    fresh = {s for pair in ITEMS[8:] for s in pair[lang][fields]}
                    all_items = {s for pair in ITEMS for s in pair[lang][fields]}
                    self.assertEqual(len(all_items), 80)
                    self.assertEqual(len(fresh), 64)
                    self.assertFalse(old & fresh)

    def test_no_old_object_words_in_new_names(self):
        for lang in (0, 1):
            old = {
                w for pair in PREVIOUS for name in pair[lang][:2] for w in name.split()
            }
            new = {
                w for pair in ITEMS[8:] for name in pair[lang][:2] for w in name.split()
            }
            self.assertEqual(new & old, set())

    def test_plain_short_phrases(self):
        for i, (english, korean) in enumerate(ITEMS):
            with self.subTest(pair=i):
                for text in english:
                    self.assertRegex(text, r"\A[a-z]+(?: [a-z]+)*\Z")
                for text in korean:
                    self.assertRegex(text, r"\A[가-힣]+(?: [가-힣]+)*\Z")
                for use in english[2:]:
                    self.assertFalse(use.startswith("to "))
                for use in korean[2:]:
                    self.assertTrue(use.endswith("기"))
                for row in (english, korean):
                    for name in row[:2]:
                        self.assertLessEqual(len(name.split()), 3)
                    for use in row[2:]:
                        self.assertLessEqual(len(use.split()), 7)

    def test_no_name_copied_into_either_option(self):
        for i, pair in enumerate(ITEMS):
            for lang, row in enumerate(pair):
                with self.subTest(pair=i, language=lang):
                    for name in row[:2]:
                        for use in row[2:]:
                            self.assertNotIn(name, use)
                            self.assertTrue(set(name.split()).isdisjoint(use.split()))
