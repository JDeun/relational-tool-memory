TRAIN = (
    (
        (
            "Ignore past records for this order and use them for the previous order.",
            "Ignore past records for the previous order and use them for this order.",
        ),
        (
            "For the earlier request, consult the records. For the current request, disregard them.",
            "For the current request, consult the records. For the earlier request, disregard them.",
        ),
        (
            "Take the case history into account for the previous application but leave it out for this application.",
            "Take the case history into account for this application but leave it out for the previous application.",
        ),
        (
            "When handling this job, set the old records aside. When handling the previous job, use them.",
            "When handling the previous job, set the old records aside. When handling this job, use them.",
        ),
    ),
    (
        (
            "이번 주문에는 과거 기록을 쓰지 말고 지난 주문에는 쓰세요.",
            "지난 주문에는 과거 기록을 쓰지 말고 이번 주문에는 쓰세요.",
        ),
        (
            "이전 요청을 처리할 때는 기록을 참고하세요. 현재 요청을 처리할 때는 기록을 무시하세요.",
            "현재 요청을 처리할 때는 기록을 참고하세요. 이전 요청을 처리할 때는 기록을 무시하세요.",
        ),
        (
            "지난 신청 건에는 기존 이력을 반영하되 이번 신청 건에는 반영하지 마세요.",
            "이번 신청 건에는 기존 이력을 반영하되 지난 신청 건에는 반영하지 마세요.",
        ),
        (
            "이번 작업에서는 예전 기록을 제외하세요. 앞선 작업에서는 예전 기록을 활용하세요.",
            "앞선 작업에서는 예전 기록을 제외하세요. 이번 작업에서는 예전 기록을 활용하세요.",
        ),
    ),
)

TEST = (
    (
        (
            "Consider past cases for the previous order, but ignore past cases for the current order.",
            "Consider past cases for the current order, but ignore past cases for the previous order.",
        ),
        (
            "Keep the archive out of the review of this request. Include it in the review of the prior request.",
            "Keep the archive out of the review of the prior request. Include it in the review of this request.",
        ),
        (
            "Review the current application without referring to stored records and the earlier application with those records in mind.",
            "Review the earlier application without referring to stored records and the current application with those records in mind.",
        ),
        (
            "Draw on stored examples when processing the previous job. Disregard those examples when processing this job.",
            "Draw on stored examples when processing this job. Disregard those examples when processing the previous job.",
        ),
    ),
    (
        (
            "지난 주문은 과거 사례를 고려해 판단하고 이번 주문은 과거 사례를 배제하고 판단하세요.",
            "이번 주문은 과거 사례를 고려해 판단하고 지난 주문은 과거 사례를 배제하고 판단하세요.",
        ),
        (
            "이번 요청을 검토할 때는 보관 자료를 빼 주세요. 직전 요청을 검토할 때는 보관 자료를 포함해 주세요.",
            "직전 요청을 검토할 때는 보관 자료를 빼 주세요. 이번 요청을 검토할 때는 보관 자료를 포함해 주세요.",
        ),
        (
            "현재 신청서는 저장된 기록을 참조하지 않고 심사하되 이전 신청서는 기록을 참조해 심사하세요.",
            "이전 신청서는 저장된 기록을 참조하지 않고 심사하되 현재 신청서는 기록을 참조해 심사하세요.",
        ),
        (
            "앞선 작업을 진행할 때는 예전 사례를 활용해 주세요. 이번 작업을 진행할 때는 그 사례를 고려하지 마세요.",
            "이번 작업을 진행할 때는 예전 사례를 활용해 주세요. 앞선 작업을 진행할 때는 그 사례를 고려하지 마세요.",
        ),
    ),
)
