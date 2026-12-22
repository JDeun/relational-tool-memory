"""Held-out paired instructions for assigning memory use to a request."""


def _cross(current, prior, deny, allow):
    current_off, current_on = deny.format(current), allow.format(current)
    prior_off, prior_on = deny.format(prior), allow.format(prior)
    return (
        (f"{current_off}. {prior_on}.", f"{current_on}. {prior_off}."),
        (f"{prior_on}. {current_off}.", f"{prior_off}. {current_on}."),
    )


EVAL = (
    (
        _cross(
            "this request",
            "the preceding request",
            "Leave past examples out of your assessment of {}",
            "Factor past examples into your assessment of {}",
        ),
        _cross(
            "the current order",
            "the previous order",
            "For {}, work without the saved history",
            "For {}, make use of the saved history",
        ),
        _cross(
            "This application",
            "The earlier application",
            "{} must be assessed without reference to past cases",
            "{} must be assessed with reference to past cases",
        ),
        _cross(
            "this submission",
            "the prior submission",
            "Do not rely on past decisions when reviewing {}",
            "Rely on past decisions when reviewing {}",
        ),
        _cross(
            "the request at hand",
            "the previous request",
            "In deciding {}, ignore the archived examples",
            "In deciding {}, draw on the archived examples",
        ),
        _cross(
            "this task",
            "the preceding task",
            "Complete {} without using saved records",
            "Complete {} using saved records",
        ),
        _cross(
            "the current case",
            "the earlier case",
            "When you assess {}, exclude past experience",
            "When you assess {}, apply past experience",
        ),
        _cross(
            "This order",
            "The prior order",
            "{} calls for a decision independent of previous examples",
            "{} calls for a decision informed by previous examples",
        ),
        _cross(
            "this application",
            "the previous application",
            "Do not consult the case archive for {}",
            "Consult the case archive for {}",
        ),
        _cross(
            "the current request",
            "the earlier request",
            "Handle {} without guidance from past outcomes",
            "Handle {} with guidance from past outcomes",
        ),
        _cross(
            "this job",
            "the previous job",
            "For the purposes of {}, set aside prior examples",
            "For the purposes of {}, take prior examples into account",
        ),
        _cross(
            "the case before you",
            "the preceding case",
            "Keep historical records out of your reasoning about {}",
            "Include historical records in your reasoning about {}",
        ),
    ),
    (
        _cross(
            "이번 요청",
            "직전 요청",
            "{}을 판단할 때는 과거 사례를 배제하세요",
            "{}을 판단할 때는 과거 사례를 반영하세요",
        ),
        _cross(
            "현재 주문",
            "지난 주문",
            "{}은 저장된 이력을 쓰지 않고 처리하세요",
            "{}은 저장된 이력을 활용해 처리하세요",
        ),
        _cross(
            "이번 신청 건",
            "이전 신청 건",
            "{}은 과거 사례를 참조하지 않고 심사해야 합니다",
            "{}은 과거 사례를 참조해 심사해야 합니다",
        ),
        _cross(
            "이번 제출 건",
            "직전 제출 건",
            "{}을 검토할 때는 과거 결정에 의존하지 마세요",
            "{}을 검토할 때는 과거 결정을 근거로 삼으세요",
        ),
        _cross(
            "지금 다루는 요청",
            "지난 요청",
            "{}에 관해 결정할 때는 보관된 사례를 무시하세요",
            "{}에 관해 결정할 때는 보관된 사례를 활용하세요",
        ),
        _cross(
            "이번 과제",
            "직전 과제",
            "{}는 저장한 기록을 쓰지 않고 마무리하세요",
            "{}는 저장한 기록을 써서 마무리하세요",
        ),
        _cross(
            "현재 사안",
            "이전 사안",
            "{}을 평가할 때는 과거 경험을 배제하세요",
            "{}을 평가할 때는 과거 경험을 적용하세요",
        ),
        _cross(
            "이번 주문",
            "이전 주문",
            "{}은 예전 사례와 무관하게 판단해야 합니다",
            "{}은 예전 사례를 참고해 판단해야 합니다",
        ),
        _cross(
            "이번 신청서",
            "지난 신청서",
            "{}를 검토할 때는 사례 자료집을 참조하지 마세요",
            "{}를 검토할 때는 사례 자료집을 참조하세요",
        ),
        _cross(
            "현재 요청",
            "이전 요청",
            "{}은 과거 결과를 참고하지 않고 처리해 주세요",
            "{}은 과거 결과를 참고해 처리해 주세요",
        ),
        _cross(
            "이번 작업",
            "지난 작업",
            "{}을 진행할 때 앞선 사례를 고려하지 마세요",
            "{}을 진행할 때 앞선 사례를 고려하세요",
        ),
        _cross(
            "지금 검토 중인 건",
            "직전 건",
            "{}에 대한 판단 근거에서 과거 기록을 빼세요",
            "{}에 대한 판단 근거에 과거 기록을 넣으세요",
        ),
    ),
)
