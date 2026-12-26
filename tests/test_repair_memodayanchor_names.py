"""Synthetic two-region notices with no dependency on an experiment bank."""

import unicodedata
import unittest

from rtm_repair_memodayanchor_names import normalize


class DayAnchorNamesTest(unittest.TestCase):
    def test_requested_policy_comes_first(self):
        names = ("Glen Cove", "Maple Bay")
        text = "Glen Cove keeps the promise. Maple Bay follows the timetable. Ship to Glen Cove?"
        expected = (
            "Requested Region keeps the promise. Other Region follows the timetable. Ship to Requested Region?",
            "Other Region keeps the promise. Requested Region follows the timetable. Ship to Requested Region?",
        )
        self.assertEqual(normalize(text, names), expected)
        self.assertEqual(normalize(text, names[::-1]), expected)
        opposite = "Maple Bay keeps the promise. Glen Cove follows the timetable. Ship to Glen Cove?"
        self.assertEqual(normalize(opposite, names), expected[::-1])

    def test_requested_policy_comes_second(self):
        text = "For North-Hill, follow the list. For Élan, honor the note. What is Élan’s wait?"
        names = {"Élan", "North-Hill"}
        current, opposite = normalize(unicodedata.normalize("NFD", text), names)
        self.assertEqual(
            current,
            "For Other Region, follow the list. For Requested Region, honor the note. What is Requested Region’s wait?",
        )
        self.assertEqual(
            opposite,
            "For Requested Region, follow the list. For Other Region, honor the note. What is Requested Region’s wait?",
        )
        moved = text.replace("What is Élan", "What is North-Hill")
        self.assertEqual(normalize(moved, names), (opposite, current))

    def test_korean_particles_and_quoted_names(self):
        names = ("달빛섬", "물결숲")
        notice = "달빛섬에서는 약속을 지킵니다. 물결숲은 표준 일정입니다. 물결숲행 주문은 며칠인가요?"
        reverse = "물결숲에서는 약속을 지킵니다. 달빛섬은 표준 일정입니다. 물결숲행 주문은 며칠인가요?"
        expected = (
            "다른 지역에서는 약속을 지킵니다. 대상 지역은 표준 일정입니다. 대상 지역행 주문은 며칠인가요?",
            "대상 지역에서는 약속을 지킵니다. 다른 지역은 표준 일정입니다. 대상 지역행 주문은 며칠인가요?",
        )
        self.assertEqual(normalize(notice, names), expected)
        self.assertEqual(normalize(reverse, set(names)), expected[::-1])
        quoted = notice.replace("물결숲행", "‘물결숲’행")
        for sentence in normalize(quoted, names):
            self.assertIn("‘대상 지역’행", sentence)

    def test_renaming_places_leaves_both_outputs_unchanged(self):
        template = "{0} uses rule A, {1} uses rule B. What's the estimate for {1}?"
        original = ("Quill", "Amber")
        replacement = ("Rock Creek", "Barns")
        self.assertEqual(
            normalize(template.format(*original), original),
            normalize(template.format(*replacement), reversed(replacement)),
        )

    def test_bad_counts_overlaps_boundaries_and_scripts(self):
        for text, places in (
            ("East. West.", ("East", "West")),
            ("East. East. West.", ("East", "West")),
            ("West. East. East. West.", ("East", "West")),
            ("East. East. East.", ("East", "West")),
            ("East. West. West.", ("East", "east")),
            ("East. East End. East.", ("East", "East End")),
            ("Eastern. West. West.", ("East", "West")),
            ("Northeast. West. West.", ("East", "West")),
            ("East. West. East.", ("East", "서쪽")),
            ("East. 서쪽. East.", ("East", "서쪽")),
            ("동쪽. 서쪽. 동쪽.", ("동쪽", "서쪽", "남쪽")),
            ("동쪽. 서쪽. 동쪽.", "동서"),
            ("동쪽. 서쪽. 동쪽.", ("", "서쪽")),
            ("동쪽. 서쪽. 동쪽.", ("동쪽", None)),
        ):
            with self.subTest(text=text, places=places), self.assertRaises(ValueError):
                normalize(text, places)
