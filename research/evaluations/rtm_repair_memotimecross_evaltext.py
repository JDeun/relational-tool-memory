"""Held-out request phrases and independently interchangeable memory directives."""

NOUNS = (
    (
        ("the latest service request", "the previous service request"),
        ("the application that just came in", "the application that came in earlier"),
        ("the current change request", "the preceding change request"),
        ("the proposal on the table now", "the proposal discussed before"),
        ("this week's renewal application", "last week's renewal application"),
        ("the request we are handling now", "the request we handled last time"),
        ("the most recent repair request", "the prior repair request"),
        ("the appeal filed today", "the appeal filed yesterday"),
    ),
    (
        ("가장 최근의 서비스 요청", "이전 서비스 요청"),
        ("방금 들어온 신청 건", "앞서 들어온 신청 건"),
        ("현재의 변경 요청", "직전의 변경 요청"),
        ("지금 논의 중인 안건", "전에 논의한 안건"),
        ("이번 주 갱신 신청", "지난주 갱신 신청"),
        ("지금 처리하는 요청", "지난번에 처리한 요청"),
        ("가장 최근에 접수된 수리 요청", "그전에 접수된 수리 요청"),
        ("오늘 제기된 이의 신청", "어제 제기된 이의 신청"),
    ),
)

VERBS = (
    (
        (
            "For {}, do not look up past decisions",
            "For {}, look up past decisions",
        ),
        (
            "Handle {} without consulting the case files on record",
            "Handle {} with the help of the case files on record",
        ),
        (
            "When considering {}, ignore notes from past reviews",
            "When considering {}, refer to notes from past reviews",
        ),
        (
            "Leave archived examples out of the assessment of {}",
            "Draw on archived examples in the assessment of {}",
        ),
        (
            "In the case of {}, disregard what you learned from similar cases",
            "In the case of {}, apply what you learned from similar cases",
        ),
        (
            "Do not check the history of similar requests when reviewing {}",
            "Check the history of similar requests when reviewing {}",
        ),
        (
            "As you assess {}, keep the records of past outcomes closed",
            "As you assess {}, consult the records of past outcomes",
        ),
        (
            "Use no information from earlier cases in deciding how to handle {}",
            "Use information from earlier cases in deciding how to handle {}",
        ),
    ),
    (
        (
            "{}에 대해서는 과거 결정 내역을 조회하지 마세요",
            "{}에 대해서는 과거 결정 내역을 조회하세요",
        ),
        (
            "{}은 보관 중인 사례 자료를 보지 말고 처리하세요",
            "{}은 보관 중인 사례 자료를 참고해서 처리하세요",
        ),
        (
            "{}을 검토할 때는 예전 검토 메모를 무시하십시오",
            "{}을 검토할 때는 예전 검토 메모를 참조하십시오",
        ),
        (
            "보관된 사례를 {}에 대한 평가에서 제외하세요",
            "보관된 사례를 {}에 대한 평가에 활용하세요",
        ),
        (
            "{}의 경우 유사한 사례에서 배운 내용을 적용하지 마세요",
            "{}의 경우 유사한 사례에서 배운 내용을 적용하세요",
        ),
        (
            "유사한 요청의 처리 이력을 확인하지 말고 {}을 검토하세요",
            "유사한 요청의 처리 이력을 확인하며 {}을 검토하세요",
        ),
        (
            "{}을 평가할 때 과거 결과 기록은 열어 보지 마세요",
            "{}을 평가할 때 과거 결과 기록을 참조하세요",
        ),
        (
            "과거 사례에서 얻은 정보를 쓰지 않고 {}의 처리 방식을 정하세요",
            "과거 사례에서 얻은 정보를 활용해 {}의 처리 방식을 정하세요",
        ),
    ),
)
