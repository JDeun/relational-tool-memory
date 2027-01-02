import unittest

import numpy as np
from rtm_repair_memodayclausegate_data import cue
from rtm_repair_memodayclausegate_policy import combine


class Overlap(unittest.TestCase):
    def test_two_symmetries(self):
        for q, common, a, b in [
            ("Can I use the app?", "Visit on Monday.", "Use the app.", "Phone only."),
            (
                "고양이를 데려가도 되나요?",
                "금요일 휴무입니다.",
                "고양이도 환영합니다.",
                "동물은 금지입니다.",
            ),
        ]:
            for order in (True, False):

                def form(x, first=order, fixed=common):
                    return f"{x} {fixed}" if first else f"{fixed} {x}"

                self.assertEqual(cue(q, form(a), form(b)), 1)
                self.assertEqual(cue(q, form(b), form(a)), 1)
                self.assertEqual(cue(common, form(a), form(b)), -1)

    def test_missing_tie_and_malformed_defer(self):
        for a, b in [
            ("Food.", "No food."),
            ("One. Two.", "Three. Four."),
            ("One. Two.", "One. Two."),
            ("One. Two.", "One. Three."),
        ]:
            self.assertEqual(cue("無", a, b), 0)
        margin = np.array([[[1.0, -1.0, -1.0], [-1.0, 1.0, 1.0]]])
        hint = np.array([[-1, 0, 1]])
        np.testing.assert_array_equal(
            combine(hint, margin), [[[False, False, True], [False, True, True]]]
        )
