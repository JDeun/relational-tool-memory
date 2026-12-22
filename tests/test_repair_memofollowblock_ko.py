"""Validate the held-out Korean predicates and their fixed semantic order."""

import re
import unittest
from unicodedata import normalize

from rtm_repair_memofollow_ko import TEST as OLD_TEST
from rtm_repair_memofollow_ko import TRAIN
from rtm_repair_memofollowblock_ko import TEST


def _key(text):
    return "".join(c for c in normalize("NFKC", text) if c.isalnum())


class BlockKorean(unittest.TestCase):
    def test_new_wordings_only(self):
        seen = {_key(text) for group in TRAIN + OLD_TEST for text in group}
        self.assertEqual(len(seen), 128)
        self.assertIsInstance(TEST, tuple)
        self.assertEqual(len(TEST), 8)
        for family in TEST:
            self.assertIsInstance(family, tuple)
            self.assertEqual(len(family), 8)
            for text in family:
                self.assertEqual(text, " ".join(text.split()))
                self.assertRegex(text, r"^[가-힣67 ]+[.?]?$")
                self.assertNotIn(_key(text), seen)
                seen.add(_key(text))
        self.assertEqual(len(seen), 192)

    def test_amount_then_parallel_service_roles(self):
        for seven, six, main, kept, partner, stable, _, _ in TEST:
            self.assertIn("수량", seven)
            self.assertRegex(seven, r"7|일곱")
            self.assertRegex(six, r"6|여섯")
            self.assertEqual(re.sub(r"7|일곱", "_", seven), re.sub(r"6|여섯", "_", six))
            self.assertEqual(main.replace("주 서비스", "연계 서비스"), partner)
            self.assertEqual(kept.replace("주 서비스", "연계 서비스"), stable)
            for text in (main, kept):
                self.assertIn("주 서비스", text)
                self.assertIn("승인", text)
            self.assertRegex(main, r"다르|다를|바뀌|달라졌|차이가 있|불일치")
            self.assertRegex(kept, r"같|그대로|달라지지|차이가 없|두 번 다|일치하면")
            self.assertNotIn("불일치", kept)

    def test_pair_predicates_compare_transitions(self):
        for *_, together, single in TEST:
            for text in (together, single):
                self.assertIn("승인", text)
                self.assertNotRegex(text, r"주 서비스|연계 서비스|수량|[67]")
                self.assertRegex(
                    text, r"지난번|앞뒤|갱신|처음|두 시점|뒤집|앞선|바로 앞|예전"
                )
            self.assertIn("거나", together)
            self.assertRegex(together, r"양쪽|두 곳|둘 다|모두")
            self.assertRegex(single, r"한 곳|한쪽|하나")
