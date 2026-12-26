"""Training clauses crossing request order and permission to use prior experience."""


def _cross(current, previous, exclude, consult):
    def instruction(order, mode):
        verbs = (exclude, consult)
        clauses = (verbs[mode].format(current), verbs[1 - mode].format(previous))
        return ". ".join(clauses[:: 1 if order == 0 else -1]) + "."

    return tuple(tuple(instruction(order, mode) for mode in (0, 1)) for order in (0, 1))


TRAIN = (
    (
        _cross(
            "this request",
            "the preceding request",
            "Leave the case history out of {}",
            "Take the case history into account for {}",
        ),
        _cross(
            "this order",
            "the previous order",
            "For {}, set past records aside",
            "For {}, refer to past records",
        ),
        _cross(
            "the current application",
            "the earlier application",
            "Assess {} without relying on previous decisions",
            "Assess {} in light of previous decisions",
        ),
        _cross(
            "this ticket",
            "the last ticket",
            "When resolving {}, ignore the support history",
            "When resolving {}, draw on the support history",
        ),
        _cross(
            "this task",
            "the prior task",
            "Do not use saved examples for {}",
            "Use saved examples for {}",
        ),
        _cross(
            "The present case",
            "The previous case",
            "{} must be decided without reference to past rulings",
            "{} must be decided with reference to past rulings",
        ),
        _cross(
            "the current booking",
            "the previous booking",
            "Disregard the reservation history when processing {}",
            "Consult the reservation history when processing {}",
        ),
        _cross(
            "this submission",
            "the preceding submission",
            "In reviewing {}, give no weight to earlier results",
            "In reviewing {}, give weight to earlier results",
        ),
        _cross(
            "the current job",
            "the last job",
            "Keep stored experience out of the decision on {}",
            "Factor stored experience into the decision on {}",
        ),
        _cross(
            "This inquiry",
            "The previous inquiry",
            "{} calls for an answer independent of the archive",
            "{} calls for an answer informed by the archive",
        ),
        _cross(
            "this assignment",
            "the preceding assignment",
            "Work on {} without consulting past examples",
            "Work on {} using past examples as a guide",
        ),
        _cross(
            "this claim",
            "the earlier claim",
            "For the decision on {}, exclude historical evidence",
            "For the decision on {}, consider historical evidence",
        ),
        _cross(
            "this transaction",
            "the previous transaction",
            "Ignore the account history when checking {}",
            "Use the account history when checking {}",
        ),
        _cross(
            "the present request",
            "the last request",
            "As you handle {}, omit information from past cases",
            "As you handle {}, incorporate information from past cases",
        ),
        _cross(
            "the current review",
            "the previous review",
            "Do not let earlier findings influence {}",
            "Let earlier findings guide {}",
        ),
        _cross(
            "this appeal",
            "the preceding appeal",
            "For {}, rule without consulting precedent",
            "For {}, base your ruling on precedent",
        ),
    ),
    (
        _cross(
            "이번 요청에는",
            "지난 요청에는",
            "{} 과거 사례를 반영하지 마세요",
            "{} 과거 사례를 반영하세요",
        ),
        _cross(
            "이번 주문입니다",
            "이전 주문입니다",
            "거래 내역을 무시할 대상은 {}",
            "거래 내역을 참고할 대상은 {}",
        ),
        _cross(
            "현재 신청서",
            "직전 신청서",
            "{} 심사 시에는 기존 판정 기록을 배제하십시오",
            "{} 심사 시에는 기존 판정 기록을 활용하십시오",
        ),
        _cross(
            "이번 문의에",
            "앞선 문의에",
            "상담 이력을 보지 않고 {} 답하세요",
            "상담 이력을 참고해 {} 답하세요",
        ),
        _cross(
            "이번 작업을",
            "지난 작업을",
            "{} 할 때는 저장된 예시를 쓰지 않습니다",
            "{} 할 때는 저장된 예시를 씁니다",
        ),
        _cross(
            "이번 건입니다",
            "지난 건입니다",
            "선례와 무관하게 판단할 사안은 {}",
            "선례에 비추어 판단할 사안은 {}",
        ),
        _cross(
            "현재 예약은",
            "이전 예약은",
            "{} 이용 기록을 제외하고 처리해 주세요",
            "{} 이용 기록을 고려해서 처리해 주세요",
        ),
        _cross(
            "이번 제출물의",
            "직전 제출물의",
            "이전 평가 결과를 {} 채점에 반영하지 마십시오",
            "이전 평가 결과를 {} 채점에 반영하십시오",
        ),
        _cross(
            "지금 맡은 일은",
            "그전에 맡은 일은",
            "{} 과거 경험을 배제하고 진행하세요",
            "{} 과거 경험을 살려 진행하세요",
        ),
        _cross(
            "이번 질의입니다",
            "직전 질의입니다",
            "보관 자료를 빼고 답해야 하는 것은 {}",
            "보관 자료를 바탕으로 답해야 하는 것은 {}",
        ),
        _cross(
            "이번 과제는",
            "이전 과제는",
            "{} 예전 풀이를 참고하지 않고 해결합니다",
            "{} 예전 풀이를 참고해서 해결합니다",
        ),
        _cross(
            "이번 청구를",
            "지난 청구를",
            "누적된 심사 사례를 배제하고 {} 검토하세요",
            "누적된 심사 사례를 참조해 {} 검토하세요",
        ),
        _cross(
            "현재 거래를",
            "직전 거래를",
            "{} 확인할 때는 계좌 이력을 살피지 마세요",
            "{} 확인할 때는 계좌 이력을 살펴보세요",
        ),
        _cross(
            "이번 의뢰입니다",
            "지난 의뢰입니다",
            "기억해 둔 정보를 쓰면 안 되는 쪽은 {}",
            "기억해 둔 정보를 써야 하는 쪽은 {}",
        ),
        _cross(
            "이번 검토에서는",
            "앞선 검토에서는",
            "{} 예전 조사 결과에 의존하지 마십시오",
            "{} 예전 조사 결과를 판단 근거로 삼으십시오",
        ),
        _cross(
            "현재 이의 신청은",
            "직전 이의 신청은",
            "과거 결정과 무관하게 {} 심의하세요",
            "과거 결정을 참고하여 {} 심의하세요",
        ),
    ),
)
