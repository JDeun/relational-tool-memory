"""Novel bilingual instruction pairs with both orders and both permissions."""


def _cross(current, prior, deny, allow):
    current_off, current_on = deny.format(current), allow.format(current)
    prior_off, prior_on = deny.format(prior), allow.format(prior)
    return (
        (f"{current_off}. {prior_on}.", f"{current_on}. {prior_off}."),
        (f"{prior_on}. {current_off}.", f"{prior_off}. {current_on}."),
    )


NOVEL = (
    (
        _cross(
            "the new ticket",
            "the old ticket",
            "Resolve {} without looking at the support logs",
            "Check the support logs to resolve {}",
        ),
        _cross(
            "the case now before us",
            "the case we closed earlier",
            "Past rulings must have no bearing on {}",
            "Past rulings must guide our decision on {}",
        ),
        _cross(
            "this refund request",
            "the previous refund request",
            "When deciding {}, leave the refund history out of it",
            "When deciding {}, give the refund history some weight",
        ),
        _cross(
            "today's delivery incident",
            "yesterday's delivery incident",
            "Investigate {} without drawing on earlier incident reports",
            "Draw on earlier incident reports to investigate {}",
        ),
        _cross(
            "the current manual review",
            "the preceding manual review",
            "For {}, put the old review notes to one side",
            "For {}, refer back to the old review notes",
        ),
        _cross(
            "the reservation we just received",
            "the reservation we received earlier",
            "Skip the booking history when assessing {}",
            "Look up the booking history when assessing {}",
        ),
        _cross(
            "This defect report",
            "The previous defect report",
            "{} should be evaluated independently of past fixes",
            "{} should be evaluated in light of past fixes",
        ),
        _cross(
            "the latest inquiry",
            "the prior inquiry",
            "Answer {} without consulting saved chats",
            "Use saved chats to help answer {}",
        ),
        _cross(
            "the appeal under review",
            "the earlier appeal",
            "Exclude prior cases from the grounds for your ruling on {}",
            "Use prior cases as grounds for your ruling on {}",
        ),
        _cross(
            "this purchase order",
            "the preceding purchase order",
            "Disregard the purchasing records as you process {}",
            "Let the purchasing records inform how you process {}",
        ),
        _cross(
            "the claim on your desk now",
            "the claim you handled before",
            "Decide {} without relying on past settlements",
            "Use past settlements as a reference when deciding {}",
        ),
        _cross(
            "the present inspection request",
            "the previous inspection request",
            "In your response to {}, take no account of past findings",
            "In your response to {}, take past findings into account",
        ),
    ),
    (
        _cross(
            "새로 접수한 문의",
            "앞서 접수한 문의",
            "{}는 상담 기록을 보지 말고 해결하세요",
            "{}를 해결할 때는 상담 기록을 확인하세요",
        ),
        _cross(
            "지금 다루는 사건",
            "앞서 종결한 사건",
            "과거 판정은 {}에 대한 결정에 영향을 주어서는 안 됩니다",
            "과거 판정을 {}에 대한 결정의 지침으로 삼아야 합니다",
        ),
        _cross(
            "이번 환불 요청",
            "지난 환불 요청",
            "{}을 판단할 때는 환불 이력을 배제하세요",
            "{}을 판단할 때는 환불 이력에 비중을 두세요",
        ),
        _cross(
            "오늘 발생한 배송 사고",
            "어제 발생한 배송 사고",
            "{}는 예전 사고 보고서를 참고하지 않고 조사하세요",
            "{}를 조사할 때는 예전 사고 보고서를 참고하세요",
        ),
        _cross(
            "현재 진행하는 수동 검토",
            "직전에 진행한 수동 검토",
            "{}에서는 예전 검토 메모를 제쳐 두세요",
            "{}에서는 예전 검토 메모를 참조하세요",
        ),
        _cross(
            "방금 접수한 예약",
            "앞서 접수한 예약",
            "{}을 심사할 때는 예약 이력을 건너뛰세요",
            "{}을 심사할 때는 예약 이력을 조회하세요",
        ),
        _cross(
            "이번 결함 보고서",
            "직전 결함 보고서",
            "{}는 과거 수정 사례와 무관하게 평가해야 합니다",
            "{}는 과거 수정 사례에 비추어 평가해야 합니다",
        ),
        _cross(
            "가장 최근에 들어온 질문",
            "그전에 들어온 질문",
            "{}에는 저장된 채팅을 참조하지 않고 답하세요",
            "{}에는 저장된 채팅을 활용해 답하세요",
        ),
        _cross(
            "현재 심리 중인 이의 신청",
            "앞선 이의 신청",
            "{}에 대한 판단의 근거로 선례를 사용하지 마세요",
            "{}에 대한 판단의 근거로 선례를 활용하세요",
        ),
        _cross(
            "이번 발주서",
            "지난 발주서",
            "{}를 처리하면서 구매 내역은 무시하세요",
            "{}를 처리하면서 구매 내역을 참고하세요",
        ),
        _cross(
            "지금 맡은 청구 건",
            "전에 맡았던 청구 건",
            "{}은 과거 합의 사례에 의존하지 않고 결정하세요",
            "{}은 과거 합의 사례를 참고해 결정하세요",
        ),
        _cross(
            "이번 검사 요청",
            "이전 검사 요청",
            "{}에 답할 때는 과거 검사 결과를 고려하지 마세요",
            "{}에 답할 때는 과거 검사 결과를 고려하세요",
        ),
    ),
)
