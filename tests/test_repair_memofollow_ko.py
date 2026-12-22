"""Validate wording coverage and the order of Korean follow-up conditions."""

import re
import unittest

from rtm_repair_memofollow_ko import TEST, TRAIN


class FollowKorean(unittest.TestCase):
    def test_distinct_families_without_output_labels(self):
        seen = set()
        for split in (TRAIN, TEST):
            self.assertIsInstance(split, tuple)
            self.assertEqual(len(split), 8)
            for family in split:
                self.assertIsInstance(family, tuple)
                self.assertEqual(len(family), 8)
                for text in family:
                    self.assertRegex(text, r"^[가-힣67 ]+[.?]?$")
                    self.assertEqual(text, " ".join(text.split()))
                    key = re.sub(r"[ .?]", "", text)
                    self.assertNotIn(key, seen)
                    seen.add(key)
        self.assertEqual(len(seen), 128)

    def test_quantity_and_parallel_service_bindings(self):
        for family in TRAIN + TEST:
            seven, six = family[:2]
            self.assertIn("수량", seven)
            self.assertEqual(len(re.findall(r"7|일곱", seven)), 1)
            self.assertEqual(len(re.findall(r"6|여섯", six)), 1)
            self.assertEqual(
                re.sub(r"7|일곱", "_", seven), re.sub(r"6으?|여섯", "_", six)
            )
            for main, partner in zip(family[2:4], family[4:6], strict=True):
                self.assertIn("주 서비스", main)
                self.assertIn("승인", main)
                self.assertEqual(main.replace("주 서비스", "연계 서비스"), partner)
            self.assertNotRegex(family[2], r"유지|변함이 없|그대로|차이가 없")
            self.assertRegex(family[3], r"같|그대로|없|일치|유지|다르지|달라지지")

    def test_comparisons_describe_changes(self):
        for family in TRAIN + TEST:
            same, different = family[-2:]
            for text in (same, different):
                self.assertIn("승인", text)
                self.assertNotRegex(text, r"주 서비스|연계 서비스|수량|[67]")
                self.assertRegex(
                    text, r"바[뀌뀐꾸]|달라|변화|변경|다[른를]|번복|차이|뒤집"
                )
            self.assertIn("거나", same)
            self.assertRegex(same, r"두 |둘|양쪽|모두")
            self.assertRegex(different, r"하나|한쪽|한 곳|한 서비스")
