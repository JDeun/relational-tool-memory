"""Language controls made independently of the paired directive panels."""

import unittest

from rtm_repair_memobindraw_lexical import lexical


class LexicalTest(unittest.TestCase):
    def contrast(self, now, prior, positive, negative):
        for first, second, expected in (
            (positive.format(now), negative.format(prior), 1),
            (positive.format(prior), negative.format(now), -1),
        ):
            for text in (f"{first}. {second}.", f"{second}. {first}."):
                with self.subTest(text=text):
                    self.assertEqual(lexical(text), expected)

    def test_english_attachment_and_order(self):
        self.contrast(
            "this order",
            "the preceding order",
            "Consult the prior record for {}",
            "Leave the old record out when handling {}",
        )
        self.contrast(
            "the current application",
            "the earlier application",
            "When reviewing {}, take earlier experience into account",
            "For {}, work without drawing on earlier experience",
        )
        self.contrast(
            "the request at hand",
            "the last request",
            "For {}, keep previous examples in mind",
            "Keep previous examples out of the assessment of {}",
        )

    def test_negation_and_passive_voice(self):
        self.contrast(
            "the present task",
            "the previous task",
            "Don’t ignore saved notes for {}",
            "Do not rely on stored notes for {}",
        )
        self.contrast(
            "this request",
            "the prior request",
            "For {}, the archive should not be excluded",
            "For {}, the archive must not be used",
        )

    def test_korean_inflection_and_scope(self):
        self.contrast(
            "금번 주문",
            "지난 주문",
            "{}에는 직전 경험을 반영해 주세요",
            "{}에서는 직전 경험을 배제해 주세요",
        )
        self.contrast(
            "지금 요청",
            "앞선 요청",
            "이전 기록을 {}에 쓸 때는 무시하지 마십시오",
            "이전 기록을 {}에는 쓰지 마십시오",
        )
        self.contrast(
            "현재 작업",
            "직전 작업",
            "{}은 참고 자료를 빼지 않습니다",
            "{}은 참고 자료를 활용해서는 안 됩니다",
        )
        self.contrast(
            "이 신청",
            "이전 신청",
            "{}에는 과거 이력도 넣으세요",
            "{}에는 과거 이력을 안 넣어요",
        )

    def test_resolve_one_unknown_predicate_by_contrast(self):
        self.assertEqual(
            lexical(
                "For the last order, skip the examples. For this order, do the opposite."
            ),
            1,
        )
        self.assertEqual(
            lexical("이번 건은 반대로 하세요. 지난 건은 기록에 의존하세요."), -1
        )

    def test_abstention(self):
        for text in (
            "Use the records. Ignore the records.",
            "Use the records for this order. Ignore them for this order.",
            "Consult the notes for this job. Use the notes for the prior job.",
            "이번 요청은 처리하세요. 이전 요청도 처리하세요.",
            "지금 요청은 기록을 빼세요. 앞선 요청도 기록을 제외하세요.",
            "기록을 사용하세요. 기록을 제외하세요.",
            "Use the records for this job.",
            "",
        ):
            with self.subTest(text=text):
                self.assertEqual(lexical(text), 0)
