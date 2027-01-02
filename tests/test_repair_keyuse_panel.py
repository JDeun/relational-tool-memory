"""Synthetic routing and display checks for the bilingual item-use panel."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_keyuse_panel as questions

_WORDS = (
    ("umbrella", "scissors", "stay dry in the rain", "cut paper"),
    ("우산", "가위", "비를 피하기", "종이 자르기"),
)


class KeyUsePanel(unittest.TestCase):
    def setUp(self):
        routes = np.repeat(list(np.ndindex(8, 2)), 8, axis=0)
        self.index = np.random.default_rng(7390).permutation(routes)

    def test_calibration_and_event_allocation(self):
        original = self.index.copy()
        data = questions.panel(self.index)
        self.assertEqual(set(data), {"route", "prefix", "suffix"})
        for key in ("prefix", "suffix"):
            self.assertEqual(data[key].shape, (320,))
            self.assertEqual(data[key].dtype.kind, "U")
        route = data["route"]
        self.assertEqual(route.shape, (320, 5))
        self.assertIn(route.dtype.kind, "iu")
        np.testing.assert_array_equal(route[:, :4], list(np.ndindex(40, 2, 2, 2)))
        np.testing.assert_array_equal(route[:64, -1], -1)
        test = route[64:]
        np.testing.assert_array_equal(test[::2, -1], test[1::2, -1])
        np.testing.assert_array_equal(np.sort(test[::2, -1]), np.arange(128))
        np.testing.assert_array_equal(test[:, 1], self.index[test[:, -1], 1])
        rng = np.random.default_rng(739001)
        for lang in (0, 1):
            chosen = test[(test[:, 1] == lang) & (test[:, 3] == 0), -1]
            expected = rng.permutation(np.flatnonzero(self.index[:, 1] == lang))
            np.testing.assert_array_equal(chosen, expected)
        np.testing.assert_array_equal(self.index, original)

    def test_every_display_and_both_keys(self):
        data = questions.panel(self.index)
        for prefix, suffix, row in zip(
            data["prefix"], data["suffix"], data["route"], strict=True
        ):
            item, lang, reverse_items, reverse_actions, _ = row
            title = "선택한 물건 번호: " if lang else "Selected item: "
            ending = "답 (A 또는 B):" if lang else "Answer (A or B):"
            lines = prefix.split("\n")
            answers = suffix.split("\n")
            self.assertEqual(len(lines), 3)
            self.assertEqual(lines[-1], title)
            self.assertEqual(len(answers), 5)
            self.assertEqual(answers[0], "")
            self.assertEqual(answers[-1], ending)
            self.assertTrue(answers[1].endswith("?"))
            words = questions.ITEMS[item][lang]
            for key in (0, 1):
                canonical = key ^ reverse_items
                display = canonical ^ reverse_actions
                self.assertEqual(lines[key], f"{key + 1}. {words[canonical]}")
                verb = "" if lang else "To "
                self.assertEqual(
                    answers[2 + display],
                    f"{'AB'[display]}. {verb}{words[2 + canonical]}",
                )
        np.testing.assert_array_equal(data["prefix"][::2], data["prefix"][1::2])

    def test_prefix_suffix_examples_and_operation_independence(self):
        with patch.object(questions, "ITEMS", (_WORDS,) * 40):
            data = questions.panel(self.index)
            shifted = self.index.copy()
            shifted[:, 0] = 7 - shifted[:, 0]
            other = questions.panel(shifted)
        for k in data:
            np.testing.assert_array_equal(data[k], other[k])
        self.assertEqual(data["prefix"][0], "1. umbrella\n2. scissors\nSelected item: ")
        self.assertEqual(
            data["suffix"][0],
            "\nWhat is the selected item typically used for?\nA. To stay dry in the rain\nB. To cut paper\nAnswer (A or B):",
        )
        self.assertEqual(data["prefix"][7], "1. 가위\n2. 우산\n선택한 물건 번호: ")
        self.assertEqual(
            data["suffix"][7],
            "\n선택한 물건은 보통 어떤 용도로 쓰나요?\nA. 종이 자르기\nB. 비를 피하기\n답 (A 또는 B):",
        )

    def test_reject_answer_fields_and_invalid_routes(self):
        for invalid in (
            np.column_stack((self.index, np.ones(128, dtype=int))),
            self.index[:-1],
            self.index.astype(float),
            np.zeros_like(self.index),
            self.index + [0, 1],
            self.index + [1, 0],
        ):
            with self.assertRaises(ValueError):
                questions.panel(invalid)
