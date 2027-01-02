"""Training phrases for independently crossing time references and memory use."""

NOUNS = (
    (
        ("the current request", "the previous request"),
        ("the latest question", "the preceding question"),
        ("the application under review", "the application reviewed earlier"),
        ("the case just assigned", "the case assigned earlier"),
        ("the order just received", "the order received previously"),
        ("the ongoing consultation", "the prior consultation"),
        ("the item now under discussion", "the item previously under discussion"),
        ("the matter being considered", "the matter considered earlier"),
    ),
    (
        ("이번 요청", "지난 요청"),
        ("최신 질문", "직전 질문"),
        ("현재 심사 중인 신청", "앞서 심사를 마친 신청"),
        ("지금 맡은 의뢰 건", "그전에 맡은 의뢰 건"),
        ("방금 들어온 주문", "이전에 들어온 주문"),
        ("진행 중인 상담", "앞서 진행한 상담"),
        ("지금 논의하는 안건", "지난번에 논의한 안건"),
        ("검토 중인 사안", "앞서 검토한 사안"),
    ),
)

VERBS = (
    (
        ("Disregard past records for {}", "Consult past records for {}"),
        (
            "For {}, exclude information from earlier cases",
            "For {}, include information from earlier cases",
        ),
        (
            "Set stored examples aside when handling {}",
            "Draw on stored examples when handling {}",
        ),
        (
            "Give past experience no weight in {}",
            "Give past experience due weight in {}",
        ),
        (
            "With respect to {}, ignore prior decisions",
            "With respect to {}, consider prior decisions",
        ),
        (
            "Handle {} without using archived information",
            "Handle {} by using archived information",
        ),
        (
            "When dealing with {}, disregard the history",
            "When dealing with {}, consult the history",
        ),
        ("For {}, put previous findings aside", "For {}, draw on previous findings"),
    ),
    (
        ("{}에는 과거 기록을 무시하세요", "{}에는 과거 기록을 참고하세요"),
        (
            "{}을 처리할 때는 이전 사례를 배제하세요",
            "{}을 처리할 때는 이전 사례를 반영하세요",
        ),
        (
            "{}에 대해서는 저장된 예시를 제외하십시오",
            "{}에 대해서는 저장된 예시를 활용하십시오",
        ),
        (
            "{}에서는 과거 경험을 고려하지 마세요",
            "{}에서는 과거 경험을 고려해 주세요",
        ),
        (
            "기존 판단은 {}에 반영하지 마십시오",
            "기존 판단은 {}에 반영해 주십시오",
        ),
        (
            "보관 자료를 빼고 {}을 처리하세요",
            "보관 자료를 토대로 {}을 처리하세요",
        ),
        (
            "{}의 경우 기존 이력을 배제해 주세요",
            "{}의 경우 기존 이력을 반영해 주세요",
        ),
        (
            "{}은 예전 결과를 무시하고 처리합니다",
            "{}은 예전 결과를 참고해 처리합니다",
        ),
    ),
)
